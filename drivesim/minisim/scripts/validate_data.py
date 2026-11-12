#!/usr/bin/env python3
"""The validation report: is this scenario set fit to evaluate a policy on?

    python scripts/validate_data.py --data $DATA --limit 100
    python scripts/validate_data.py --data /data/lab --csv validate.csv

Two numbers matter before any policy is judged:

  * the expert-action replay error. The expert's actions are recovered from the log by inverting
    the motion model; replaying them in closed loop must return almost exactly the logged path.
    If it does not, the simulator and the log disagree, and a policy's closed-loop error would be
    partly the simulator's.
  * the judges on the logged states. The synthetic expert in the bundled dataset is generated
    to avoid collisions and stay on the road. Unexpected events in its logs indicate a data or
    judge consistency issue that should be investigated before evaluating policies.

Passing these checks establishes basic consistency on the logged states. It does not rule out
all simulator errors in states a learned policy may visit. The script exits non-zero if a check fails.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch   # noqa: E402

from minisim import SimConfig, obs_dim   # noqa: E402
from minisim.data import dataset_seed, load_subset, scenario_files   # noqa: E402
from minisim.rollout import expert_policy, run_episodes   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--limit", type=int, default=0, help="only the first N scenarios (0: all)")
ap.add_argument("--csv", default="", help="also write one row per scenario here")
ap.add_argument("--ade-max", type=float, default=0.30, help="largest acceptable mean replay ADE [m]")
ap.add_argument("--threads", type=int, default=0)
A = ap.parse_args()
if A.threads:
    torch.set_num_threads(A.threads)

cfg = SimConfig()
files = scenario_files(A.data)
toks = sorted(files)
if A.limit:
    toks = toks[:A.limit]
if not toks:
    raise SystemExit(f"no .npz scenarios in {A.data}")
print(f"data   {A.data}")
print(f"       {len(files)} scenarios, validating {len(toks)}")
seed = dataset_seed(data_dir=A.data)
print(f"seed   {seed if seed is not None else 'not recorded (dataset.json missing)'}")

bank = load_subset(A.data, toks, cfg, "cpu", verbose=False)
types = {}
for m in bank.meta:
    types[m["scenario_type"]] = types.get(m["scenario_type"], 0) + 1
print("types  " + ", ".join(f"{k} {v}" for k, v in sorted(types.items(), key=lambda kv: -kv[1])))
print(f"steps  {bank.T} per scenario at dt={cfg.dt} s  ({(bank.T - 1) * cfg.dt:.0f} s)")
print(f"obs    {obs_dim(cfg)} numbers")
print(f"agents {np.mean([p.stats['agents_kept'] for p in bank.procs]):.1f} per scenario on average")

ids = np.arange(bank.S)
rep = run_episodes(bank, expert_policy, ids, cfg)
log = run_episodes(bank, expert_policy, ids, cfg, reset_every=1)

ade = rep["ade"]
p50, p90, p99, mx = (float(np.percentile(ade, q)) for q in (50, 90, 99, 100))
print("\nexpert-action replay (closed loop, the expert's own actions)")
print(f"  ADE to the log   median {p50:.3f} m   90th {p90:.3f} m   99th {p99:.3f} m   max {mx:.3f} m")
print(f"  at-fault {rep['at_fault'].mean():.4f}   off-road {rep['offroad'].mean():.4f}   "
      f"any collision {rep['collision'].mean():.4f}   score {rep['score'].mean():.4f}")
print("judges on the logged states (reset to the log every step)")
print(f"  at-fault {log['at_fault'].mean():.4f}   off-road {log['offroad'].mean():.4f}   "
      f"any collision {log['collision'].mean():.4f}   ADE {log['ade'].mean():.4f} m")

# are the stored agent velocities world-frame derivatives of the stored positions?
verr = 0.0
for p in bank.procs:
    if p.agents.shape[0] == 0:
        continue
    d = np.gradient(p.agents[..., :2], cfg.dt, axis=1)
    v = p.agents_valid
    inner = v & np.pad(v[:, :-2] & v[:, 2:], ((0, 0), (1, 1)))   # skip spawn / despawn steps (real logs)
    verr = max(verr, float(np.abs(d - p.agents[..., 3:5])[inner].max(initial=0.0)))
# is the logged ego speed consistent with its own displacement?
d_ego = np.linalg.norm(np.diff(bank.ego_log[:, :, :2].numpy(), axis=1), axis=2)
v_mid = 0.5 * (bank.ego_log[:, :-1, 3].numpy() + bank.ego_log[:, 1:, 3].numpy())
eerr = float(np.abs(d_ego - v_mid * cfg.dt).max())
print("frames and units")
print(f"  agent velocity vs d(position)/dt: max {verr:.4f} m/s   (world frame)")
print(f"  ego speed vs its own step length: max {eerr:.4f} m")

checks = [
    ("replay ADE is small", float(ade.mean()) <= A.ade_max, f"mean {float(ade.mean()):.3f} m"),
    ("no at-fault collision on the logged states", log["at_fault"].mean() == 0, ""),
    ("no off-road on the logged states", log["offroad"].mean() == 0, ""),
    ("no collision of any kind on the logged states", log["collision"].mean() == 0, ""),
    ("expert replay reaches the end of the route", rep["progress_ratio"].mean() > 0.99,
     f"{rep['progress_ratio'].mean():.4f}"),
    ("agent velocities are world-frame", verr < 0.05, f"max {verr:.4f} m/s"),
]
print()
ok = True
for name, good, detail in checks:
    ok &= bool(good)
    print(f"  {'PASS' if good else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")

if A.csv:
    with open(A.csv, "w", newline="") as fh:
        fh.write("token,scenario_type,agents,T,s_end,replay_ade,replay_at_fault,replay_offroad,"
                 "log_at_fault,log_offroad,log_collision\n")
        for i, m in enumerate(bank.meta):
            fh.write(f"{m['token']},{m['scenario_type']},{bank.procs[i].stats['agents_kept']},"
                     f"{bank.procs[i].T},{bank.procs[i].s_end:.2f},{ade[i]:.4f},"
                     f"{rep['at_fault'][i]:.0f},{rep['offroad'][i]:.0f},"
                     f"{log['at_fault'][i]:.0f},{log['offroad'][i]:.0f},{log['collision'][i]:.0f}\n")
    print(f"\nwrote {A.csv}")

print(f"\n{'VALIDATION PASSED' if ok else 'VALIDATION FAILED'}")
sys.exit(0 if ok else 1)
