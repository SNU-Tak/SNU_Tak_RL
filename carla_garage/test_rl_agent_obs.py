"""rl_agent's live bank vs PlantEnv on SNU windows: same observation (except the BEV key's scenario index) and the same
safety projection. CPU: CUDA_VISIBLE_DEVICES= python carla_garage/test_rl_agent_obs.py (from plant2/)."""
import os
import sys
import types

for m in ("carla", "data_agent", "deploy_chain"):      # rl_agent's CARLA-side imports are not needed here
    sys.modules[m] = types.ModuleType(m)
sys.modules["data_agent"].DataAgent = object
sys.modules["deploy_chain"].DeployChain = object
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.join(HERE, "..", "drivesim"))
import torch  # noqa: E402
import rl_agent as R  # noqa: E402
P = R.P
from minisim import SimConfig  # noqa: E402
from minisim.data import load_subset  # noqa: E402

DATA = "../datasets/sim_v5"
cfg = SimConfig()
toks = [t for t in P.select_tokens(DATA, "plant_snu", 0) if P.is_snu(t)]
_, va = P.route_split(toks)
bank = load_subset(DATA, [toks[i] for i in va[:12]], cfg, device="cpu")
P.use_ego_size(bank)
actor = P.make_actor("cpu", "../runs/sim_v6/rl/rl_00350.pt")
actor.eval()
env = P.PlantEnv(bank, cfg, num_envs=len(va[:12]), reactive_frac=1.0, chain=True)
obs, _ = env.reset(torch.arange(len(va[:12])))
worst, n, ray_diff, act_diff = 0.0, 0, 0.0, 0.0
with torch.no_grad():
    for step in range(25):
        u, _ = actor.sample(torch.zeros(env.num_envs, 2), obs["actor_observations"], n_samples=env.num_envs)
        if step % 6 == 5:
            ag, av = env.agent_state()
            for e in range(env.num_envs):
                sc = int(env.sc[e])
                live = R.LiveEnv(R.live_bank(bank.route[sc, :int(bank.route_len[sc])].numpy()))
                live.bank.speed_limit[:] = bank.speed_limit[sc]
                j = torch.nonzero(av[e]).flatten()
                rows = [tuple(ag[e, i, :5].tolist()) + tuple(bank.agents_size[sc, i].tolist()) + (int(bank.agents_type[sc, i]),)
                        for i in j]
                rows.sort(key=lambda r: (r[0] - float(env.x[e])) ** 2 + (r[1] - float(env.y[e])) ** 2)
                R.set_agents(live, rows)
                for k in ("x", "y", "yaw", "v", "s", "lat"):
                    getattr(live, k)[:] = getattr(env, k)[e]
                o = P.plant_obs(live.bank, live.sc, live.x, live.y, live.yaw, live.v, live.s, None, env.hist[e:e + 1],
                                agents=(live.ag, live.ok))
                ref = obs["actor_observations"][e:e + 1]
                d = (o - ref).abs()
                d[:, -4] = 0                                   # BEV key scenario index (live bank: 0)
                r0 = 3 + 2 * P.N_ROUTE                         # rays: whole-town raster vs the window crop; critic only
                ray_diff = max(ray_diff, float(d[:, r0:r0 + P.N_RAY].max()))
                d[:, r0:r0 + P.N_RAY] = 0
                ua, _ = actor.sample(torch.zeros(1, 2), o, n_samples=1)
                ub, _ = actor.sample(torch.zeros(1, 2), ref, n_samples=1)
                act_diff = max(act_diff, float((ua - ub).abs().max()))
                worst = max(worst, float(d.max()))
                if float(d.max()) > 1e-3:
                    i0, segs = 0, {}
                    for name, w in (("ego", 3), ("route", 2 * P.N_ROUTE), ("rays", P.N_RAY), ("objs", 7 * P.N_OBJ),
                                    ("hist", P.HIST_DIM), ("key", P.KEY_DIM)):
                        segs[name] = round(float(d[0, i0:i0 + w].max()), 3)
                        i0 += w
                    print("diff", e, step, segs, bank.tokens[sc][-30:])
                pa = P.project_action(live, u[e:e + 1].clamp(-1, 1))
                sub = types.SimpleNamespace(bank=bank, sc=env.sc[e:e + 1], s=env.s[e:e + 1], x=env.x[e:e + 1],
                                            y=env.y[e:e + 1], v=env.v[e:e + 1], lat=env.lat[e:e + 1], cfg=cfg,
                                            device=env.device, agent_state=lambda e=e: (ag[e:e + 1], av[e:e + 1]))
                pr = P.project_action(sub, u[e:e + 1].clamp(-1, 1))
                worst = max(worst, float((pa - pr).abs().max()))
                n += 1
        obs, _, _, _ = env.step(u)
print(f"{n} states, max |live - PlantEnv|: obs w/o rays {worst:.2e}, rays {ray_diff:.1f} m, policy action {act_diff:.2e}")
assert worst < 1e-3 and act_diff < 1e-4, (worst, act_diff)
print("rl_agent obs / projection ok")
