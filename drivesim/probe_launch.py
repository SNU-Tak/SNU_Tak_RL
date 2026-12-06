"""Launch probe (12-06): what accel does a policy command at rest? Deterministic closed loop (as plantsim.evaluate,
chain on) on SNU validation windows; at every decision with the ego stopped (v < 0.1) while the logged expert at the
same time drives (> 1 m/s), record the commanded accel a = 8 u. Prints its distribution and the share below the
CARLA launch threshold (plantsim.CHAIN a_launch_min).

  python probe_launch.py --ckpt ../runs/sim_v12/bc/best.pt --data ../datasets/sim_v12h [--n 200 --device cpu]
"""
import argparse

import numpy as np
import torch

import plantsim as P
from minisim import SimConfig
from minisim.data import load_subset

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--device", default="cpu")
ap.add_argument("--reactive", action="store_true")
A = ap.parse_args()
cfg = SimConfig()
toks = [t for t in P.select_tokens(A.data, "snu") if P.is_snu(t)]
_, va = P.route_split(toks)
bank = load_subset(A.data, [toks[i] for i in va], cfg, device=A.device, verbose=False)
P.use_ego_size(bank)
ids = P.moving_ids(bank, list(range(len(bank.tokens))))[:A.n]
actor = P.make_actor(A.device, A.ckpt)
actor.eval()
env = P.PlantEnv(bank, cfg, num_envs=len(ids), project=True, reactive_frac=1.0 if A.reactive else 0.0, chain=True)
obs, _ = env.reset(torch.as_tensor(ids, device=bank.route.device))
alive = torch.ones(len(ids), dtype=torch.bool)
acc, wait, stuck = [], [], np.zeros(len(ids))
with torch.no_grad():
    while bool(alive.any()):
        u, _ = actor.sample(torch.zeros(len(ids), P.act_dim(actor)), obs["actor_observations"], n_samples=len(ids))
        v_exp = bank.ego_log[env.sc, env.t.clamp(max=bank.T - 1), 3]
        m = alive & (env.v < 0.1) & (v_exp > 1.0)
        u = P.go_rule(u.clamp(-1, 1), env.v)                             # the command the chain gets
        acc.append((u[m, 0].clamp(-1, 1) * 8).numpy())
        mw = alive & (env.v < 0.1) & (v_exp < 0.1)                       # the expert stands too: should wait
        wait.append((u[mw, 0].clamp(-1, 1) * 8).numpy())
        stuck += m.numpy() * P.DECISION * cfg.dt
        obs, _, _, info = env.step(u)
        if "episodes" in info:
            alive[info["episodes"]["env_index"]] = False
a = np.concatenate(acc)
thr = P.CHAIN["a_launch_min"]
print(f"{A.ckpt}: {len(a)} rest decisions while the expert drives, in {int((stuck > 0).sum())} / {len(ids)} episodes")
if len(a):
    print("accel cmd [m/s^2] p10 / p25 / p50 / p75 / p90:", " / ".join(f"{np.percentile(a, q):.2f}" for q in (10, 25, 50, 75, 90)))
    print(f"  < 0 (braking / holding) {np.mean(a < 0):.2f}   0 .. {thr} (too small to launch) {np.mean((a >= 0) & (a < thr)):.2f}"
          f"   >= {thr} {np.mean(a >= thr):.2f}")
    print(f"  stuck time per affected episode: median {np.median(stuck[stuck > 0]):.1f} s")
w = np.concatenate(wait)
if len(w):
    print(f"expert stands too (should wait): {len(w)} decisions; accel cmd p10 / p25 / p50 / p75 / p90:",
          " / ".join(f"{np.percentile(w, q):.3f}" for q in (10, 25, 50, 75, 90)), f"; < 0 {np.mean(w < 0):.2f}")
    for e in (0.0, 0.005, 0.01, 0.015):
        print(f"  rule 'a > {e}' at rest: launches {np.mean(a > e):.2f} of go-cases, {np.mean(w > e):.2f} of wait-cases")
