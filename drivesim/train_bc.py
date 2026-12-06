#!/usr/bin/env python3
"""BC of the PlanT-Flow control policy on minisim CARLA windows: flow matching on the expert's 5 Hz action.

    python train_bc.py --data ../datasets/sim_v1 --init ../runs/PlanTFlow_s1_1016_1354/last.ckpt \
        --out ../runs/sim_bc_v1 --device cuda --steps 60000

Samples (scenario, even step) at random each batch and builds the observation on the fly from the bank (no
dataset materialised). Every --eval-every steps: deterministic closed loop on the validation routes, with
and without the safety projection. Writes <out>/bc_<step>.pt and <out>/last.pt ({"actor": state_dict, ...}).
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

import plantsim as P
from minisim import SimConfig
from minisim.data import load_subset

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--init", default="", help="PlanT-Flow Lightning checkpoint (encoder) or a plantsim checkpoint")
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--dagger", nargs="*", default=[], help="dagger_minisim.py sample files (obs, expert label) to mix in")
ap.add_argument("--dagger-frac", type=float, default=0.3, help="share of each batch drawn from the --dagger samples")
ap.add_argument("--window-stride", type=int, default=0, help="keep windows starting every N source frames (40 = 10 s); 0 = all")
ap.add_argument("--steps", type=int, default=60000)
ap.add_argument("--act-dim", type=int, default=0, help="3: + the go channel (plantsim.ACT_DIM); 0 = the --init checkpoint's")
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-4, help="encoder; new layers get 3x")
ap.add_argument("--limit", type=int, default=0, help="first N scenarios only (smoke tests)")
ap.add_argument("--eval-every", type=int, default=5000)
ap.add_argument("--eval-num", type=int, default=512)
ap.add_argument("--amp", action="store_true", help="bf16 autocast")
ap.add_argument("--keep-stops", action="store_true", help="keep the 'stopped on a clear road' samples "
                "(plantsim.unexplained_stop: red lights / stop signs the policy cannot see)")
ap.add_argument("--hist-drop", type=float, default=0.25, help="fraction of samples with the history blanked (known "
                "flag 0): against copying its own past action")
ap.add_argument("--snu-buses", type=float, default=2 / 3, help="share of the still vehicles in SNU windows made bus-sized (deploy scene, plantsim.snu_buses); 0: off")
ap.add_argument("--pass-weight", type=int, default=1, help="windows where the expert overtakes a standing vehicle "
                "(plantsim.overtake_windows) appear this many times in the training draw")
ap.add_argument("--sources", default="plant", choices=("plant", "plant_snu", "all", "snu"), help="plant: PlanT 2.0 HF data only; plant_snu: + our SNU map windows")
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
torch.manual_seed(0)

cfg = SimConfig()
tokens = [t for t in P.select_tokens(A.data, A.sources, A.limit) if "+" not in t]   # hard scenes: RL only
if A.window_stride:
    tokens = [t for t in tokens if P.window_start(t) % A.window_stride == 0]
t0 = time.time()
bank = load_subset(A.data, tokens, cfg, device=A.device)
P.use_ego_size(bank)                               # SNU robotaxi body (4WS, see plantsim.EGO_SIZE)
if A.snu_buses > 0:
    print(f"SNU still vehicles made buses: {P.snu_buses(bank, A.snu_buses)}")
print(f"bank {bank} in {time.time() - t0:.0f} s")
tr, va = P.route_split(bank.tokens)
if not va:
    va = tr[-max(1, len(tr) // 20):]
print(f"train {len(tr)} / val {len(va)} windows")
with torch.no_grad():                              # how much the stop filter drops
    _sc = torch.tensor(tr, device=A.device)[torch.randint(len(tr), (4096,), device=A.device)]
    _t = torch.randint((bank.T - 1) // P.DECISION, (4096,), device=A.device) * P.DECISION
    _o, _u = P.logged_obs(bank, _sc, _t), P.expert_u(bank, _sc, _t, cfg)
    print(f"stopped samples {float((_o[:, 0] < P.STOP_V).float().mean()):.1%}, of them on a clear road (dropped "
          f"unless --keep-stops) {float(P.unexplained_stop(_o, _u, accel_scale=cfg.action.accel_scale).float().mean()):.1%} of all")
if A.pass_weight > 1:                                # rare overtaking examples (SNU expert: ~3 % of blocked buses)
    ov = set(P.overtake_windows(bank, tr))
    print(f"overtaking windows {len(ov)} ({sum(P.is_snu(bank.tokens[i]) for i in ov)} SNU) x{A.pass_weight}")
    tr = [i for i in tr for _ in range(A.pass_weight if i in ov else 1)]
tr_t = torch.tensor(tr, device=A.device)
dg_obs = dg_u = None
if A.dagger:                                         # DAgger samples: the BEV key's scenario index -> this bank's
    pos = {t: i for i, t in enumerate(bank.tokens)}  # window with the same raster (a hard scene's base window)
    os_, us_ = [], []
    for f in A.dagger:
        d = torch.load(f, map_location="cpu")
        idx = torch.tensor([pos.get(t.split("+")[0], -1) for t in d["tokens"]])
        keep = idx >= 0
        o = d["obs"][keep].clone()
        o[:, -P.KEY_DIM] = idx[keep].float()
        os_.append(o)
        assert d["u"].shape[1] == P.ACT_DIM, f"{f}: {d['u'].shape[1]}-dim labels"
        us_.append(d["u"][keep])
        print(f"dagger {f}: {int(keep.sum())} / {len(keep)} samples")
    dg_obs, dg_u = torch.cat(os_).to(A.device), torch.cat(us_).to(A.device)
va_eval = P.moving_ids(bank, va)[:A.eval_num]      # windows where the expert actually drives

actor = P.make_actor(A.device, A.init, dim=A.act_dim or None)
D = P.act_dim(actor)

m = actor.model
enc_ids = {id(p) for p in m["condition"].enc.parameters()}
opt = torch.optim.AdamW([
    {"params": [p for p in m.parameters() if id(p) in enc_ids], "lr": A.lr, "weight_decay": 0.01},
    {"params": [p for n, p in m.named_parameters() if id(p) not in enc_ids and not n.startswith("variance")],
     "lr": 3 * A.lr, "weight_decay": 0.0}])
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[A.lr, 3 * A.lr], total_steps=A.steps, pct_start=0.03)
n_dec = (bank.T - 1) // P.DECISION
log = []
t0 = time.time()
for step in range(1, A.steps + 1):
    sc = tr_t[torch.randint(len(tr_t), (A.batch,), device=A.device)]
    t = torch.randint(n_dec, (A.batch,), device=A.device) * P.DECISION
    with torch.no_grad():
        obs = P.logged_obs(bank, sc, t)
        x1 = P.expert_u(bank, sc, t, cfg, dim=D)
        w = torch.ones(A.batch, device=A.device) if A.keep_stops else \
            (~P.unexplained_stop(obs, x1, accel_scale=cfg.action.accel_scale)).float()
        if D == 3:                                   # a launch (the expert leaves within GO_AHEAD s) looks like an
            w = torch.where(x1[:, 2] > 0, torch.ones_like(w), w)   # unexplained stop (a ~ 0 at rest): keep it
        if dg_obs is not None:                       # the last k rows: DAgger states with the expert's label
            k = int(A.dagger_frac * A.batch)
            j = torch.randint(len(dg_u), (k,), device=A.device)
            obs[-k:], x1[-k:], w[-k:] = dg_obs[j], dg_u[j], 1.0
        drop = torch.rand(A.batch, device=A.device) < A.hist_drop
        h0 = P.CRITIC_DIM - P.HIST_DIM
        obs[drop, h0:P.CRITIC_DIM] = 0.0
    x0 = torch.randn_like(x1)
    tt = torch.rand(A.batch, device=A.device)
    xt = (1 - tt[:, None]) * x0 + tt[:, None] * x1
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=A.amp and A.device.startswith("cuda")):
        v = m["flow"](xt, tt, m["condition"](obs))
    loss = (((v.float() - (x1 - x0)) ** 2).mean(1) * w).sum() / w.sum().clamp(min=1.0)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 100 == 0:
        print(f"step {step:6d}  loss {loss.item():.4f}  {(time.time() - t0) / step * 1000:.0f} ms/step", flush=True)
    if step % A.eval_every == 0 or step == A.steps:
        actor.update()
        ev = {"step": step, "loss": loss.item(),
              "proj": P.evaluate(actor, bank, cfg, va_eval, project=True),
              "raw": P.evaluate(actor, bank, cfg, va_eval, project=False)}
        log.append(ev)
        print(json.dumps(ev), flush=True)
        ck = {"actor": m.state_dict(), "step": step, "args": vars(A), "eval": ev}
        torch.save(ck, os.path.join(A.out, f"bc_{step:06d}.pt"))
        torch.save(ck, os.path.join(A.out, "last.pt"))
        json.dump(log, open(os.path.join(A.out, "log.json"), "w"), indent=1)
