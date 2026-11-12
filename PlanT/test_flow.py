"""CPU smoke test: original PlanT still runs, PlanT-Flow (+ stop flag) trains/samples, weights drop into PolicyFlow
CNF, StopGate can't flicker, NextFramePairs pairs consecutive frames, Bernoulli PPO loss pushes the right way.
Run: cd PlanT && CUDA_VISIBLE_DEVICES="" python test_flow.py
"""
import copy
import torch
from hydra import compose, initialize

from dataset import generate_batch, NextFramePairs
from lit_module import LitHFLM
from flow_model import LitPlanTFlow, StopGate, stop_flag_ppo_loss
from policyflow_torch.modules import ContinuousNormalizingFlow


def fake_batch(speed_limits, stops=None):
    samples = []
    for k, sl in enumerate(speed_limits):
        n = 5
        objs = torch.rand(n, 7) * 20
        objs[:, 0] = torch.tensor([1, 2, 2, 3, 5])  # car, 2 walkers, static, traffic light
        samples.append({
            "input": objs.tolist(), "output": torch.randint(0, 16, (n, 4)).tolist(),
            "waypoints": torch.cumsum(torch.rand(8, 2), 0).tolist(),
            "route": torch.stack([torch.arange(20.), torch.zeros(20)], 1).tolist(),
            "route_original": torch.stack([torch.arange(20.), torch.zeros(20)], 1).tolist(),
            "target_speed": 8.0, "ego_speed": 5.0, "speed_limit": sl, "BEV": torch.rand(3, 128, 128),
            "stop": float(stops[k]) if stops else 0.0,
        })
    return generate_batch(samples)


def cfg_for(model):
    with initialize(config_path="config", version_base=None):
        return compose(config_name="config", overrides=[f"model={model}"])


if __name__ == "__main__":
    torch.manual_seed(0)

    # 1) original PlanT 2.0 (category speed limit) unchanged after encode/forecast split
    plant = LitHFLM(cfg_for("PlanT"))
    _, _, (path, wps, _), _ = plant(fake_batch([0, 1]))
    assert path.shape == (2, 20, 2) and wps.shape == (2, 8, 2)

    # 2) PlanT-Flow with continuous speed limit (m/s; 30 km/h was a KeyError before)
    lit = LitPlanTFlow(cfg_for("PlanTFlow"))
    lit.log = lambda *a, **k: None
    # rows (0,1), (2,3) are frame pairs like NextFramePairs: first pair same label (consistency on), second differs
    batch = fake_batch([30 / 3.6, 80 / 3.6, 13.0, 50 / 3.6], stops=[1, 1, 0, 1])
    opt = torch.optim.Adam(lit.parameters(), lr=1e-4)
    losses = []
    for _ in range(30):
        loss = lit.training_step(batch, 0)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    assert losses[-1] < losses[0], "PlanT-Flow does not overfit one batch"

    lit.eval()
    _, _, (path, wps, speed), extra = lit(batch)
    assert path.shape == (4, 20, 2) and wps.shape == (4, 8, 2) and speed is None
    p = extra["p_stop"]
    assert p.shape == (4,) and p[0] > 0.5 and p[2] < 0.5, p  # the stop head fit its labels

    # 3) PolicyFlow compatibility: same state_dict keys, identical ODE samples
    cnf = ContinuousNormalizingFlow(
        lit.x_dim, nn_flow=copy.deepcopy(lit.model["flow"]), nn_condition=copy.deepcopy(lit.model["condition"]),
        sample_steps=lit.sample_steps, sample_step_schedule="uniform_continuous",
    )
    cnf.model.load_state_dict(lit.model.state_dict())
    cnf.eval()
    x0 = torch.randn(4, lit.x_dim)
    with torch.no_grad():
        x_cnf, _ = cnf.sample(x0, batch, n_samples=4)
    p_lit, w_lit = lit.sample(batch, x0=x0)
    p_cnf, w_cnf = lit.unpack(x_cnf)
    assert torch.allclose(p_lit, p_cnf, atol=1e-5) and torch.allclose(w_lit, w_cnf, atol=1e-5)

    # 4) StopGate: hysteresis + 10-tick dwell -> a 0.65/0.35 flickering p_stop switches at most once per 10 ticks
    gate = StopGate()
    assert gate(0.7) is True                        # first decision is immediate
    assert all(gate(0.3) for _ in range(9))         # held for the 10-tick dwell even though p dropped
    assert gate(0.3) is False                       # dwell over -> go
    flips, prev = 0, gate.stopped
    for i in range(100):
        cur = gate(0.65 if i % 2 else 0.35)
        flips += cur != prev; prev = cur
    assert flips <= 10, flips
    assert StopGate()(0.5) is False                 # inside the hysteresis band from "go": stays go

    # 5) NextFramePairs: next index of the same route, last frame of a route pairs with itself
    class Stub:
        labels = [[f"/r{r}/boxes/{i:04d}.json.gz".encode()] for r, n in [(1, 3), (2, 2)] for i in range(n)]
        def __len__(self): return len(self.labels)
        def __getitem__(self, i): return i
    assert NextFramePairs(Stub()).next == [1, 2, 2, 4, 4]

    # 6) Bernoulli PPO loss for the flag: ratio 1 -> -mean(adv); positive advantage of "stop" raises its logit
    logit = torch.zeros(3, requires_grad=True)
    flag, adv = torch.tensor([1., 1., 0.]), torch.tensor([1., 2., -1.])
    loss = stop_flag_ppo_loss(logit, logit.detach(), flag, adv)
    assert torch.isclose(loss, -adv.mean())
    loss.backward()
    assert logit.grad[0] < 0 and logit.grad[1] < 0 and logit.grad[2] < 0  # descent raises p(stop) where it paid off
    print("OK")
