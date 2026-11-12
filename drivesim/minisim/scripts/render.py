#!/usr/bin/env python3
"""Animate one scenario, one panel per policy, on the same clock.

    python minisim/scripts/render.py --data data --split data/split.json \
        --policy expert --policy runs/bc.pt --out runs/a.gif

With no ``--token`` it picks one at random from the scenarios where a policy actually fails --
which is the video the lab asks for. Pass ``--token <token>`` to render a specific one, or
``--any`` to drop the requirement that something go wrong.

The dashed outline is the logged ego, so the first moment the policy leaves the log is visible. A
panel whose episode ends freezes there with a cross, because that is what the simulator does.

``.gif`` needs nothing beyond this package. ``.mp4`` needs ffmpeg on the path.
"""
import argparse
import json
import os
import random
import sys

import numpy as np

# the repo root: minisim/scripts/<this file> -> up three
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch   # noqa: E402

from minisim import ActorCritic, SimConfig   # noqa: E402
from minisim.data import build_dataset_tokens, load_subset, read_split, scenario_files   # noqa: E402
from minisim.rollout import expert_policy, run_episodes, torch_policy   # noqa: E402
from minisim.viz import animate, rollouts_for   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--token", default="", help="which scenario; omit to pick a failure at random")
ap.add_argument("--policy", action="append", default=[],
                help="a .pt checkpoint, or 'expert'; repeat for one panel each")
ap.add_argument("--out", required=True, help="<name>.gif or <name>.mp4")
ap.add_argument("--split", default="", help="restrict an automatic pick to one side of a split")
ap.add_argument("--subset", default="test", choices=("train", "test", "all"))
ap.add_argument("--num", type=int, default=-1, help="search only the first N of the subset")
ap.add_argument("--any", action="store_true",
                help="pick any scenario, not only one where a policy fails")
ap.add_argument("--seed", type=int, default=-1, help="make the random pick reproducible")
ap.add_argument("--pre", type=float, default=5.0, help="seconds of run-up before the failure")
ap.add_argument("--post", type=float, default=4.0,
                help="seconds kept after it, so the surviving policy's behaviour is visible")
ap.add_argument("--full", action="store_true", help="the whole 15 s instead of a window")
ap.add_argument("--fps", type=int, default=10)
ap.add_argument("--threads", type=int, default=0)
A = ap.parse_args()
if A.threads:
    torch.set_num_threads(A.threads)
if not A.policy:
    raise SystemExit("give at least one --policy (a .pt checkpoint, or 'expert')")

cfg = SimConfig()
files = scenario_files(A.data)
if not files:
    raise SystemExit(f"no .npz scenarios in {A.data}")

policies = {}
for spec in A.policy:
    if spec == "expert":
        policies["expert"] = (expert_policy, cfg)
        continue
    name = os.path.splitext(os.path.basename(spec))[0]
    m, ck = ActorCritic.load(spec)
    m.eval()
    policies[name] = (torch_policy(m), SimConfig.from_dict(ck["sim_cfg"]))

# ----------------------------------------------------------------- choose the scenario
if A.token:
    if A.token not in files:
        near = [t for t in sorted(files) if A.token in t][:5]
        raise SystemExit(f"{A.token!r} is not in {A.data}"
                         + (f"; did you mean {', '.join(near)}?" if near else ""))
    bank = load_subset(A.data, [A.token], cfg, "cpu", verbose=False)
    idx = 0
else:
    pool = (build_dataset_tokens(read_split(A.split), A.subset, A.num) if A.split
            else sorted(files))
    print(f"searching {len(pool)} scenarios for one to show...")
    bank = load_subset(A.data, pool, cfg, "cpu", verbose=False)
    ids = np.arange(bank.S)
    judged = [n for n in policies if n != "expert"] or list(policies)
    fails = np.zeros(bank.S, bool)
    for name in judged:
        fn, pcfg = policies[name]
        r = run_episodes(bank, fn, ids, pcfg)
        fails |= (r["at_fault"] > 0) | (r["offroad"] > 0)
    cand = ids if A.any else ids[fails]
    if len(cand) == 0:
        raise SystemExit(
            f"none of {', '.join(judged)} failed in those {bank.S} scenarios -- nothing to "
            f"explain. Use --any to render one anyway, or widen the search with --subset all.")
    rng = random.Random(None if A.seed < 0 else A.seed)
    idx = int(rng.choice(list(cand)))
    print(f"picked {bank.meta[idx]['token']} at random from {len(cand)} "
          f"{'scenarios' if A.any else 'failures'}"
          + ("" if A.seed < 0 else f" (seed {A.seed})"))

print(f"{bank.meta[idx]['token']}  ({bank.meta[idx]['scenario_type']})")
rolls = rollouts_for(bank, idx, policies, cfg)
for name, r in rolls.items():
    end = ("at-fault collision" if r["at_fault"] else
           "off road" if r["offroad"] else "reached the end")
    print(f"  {name:10s} score {r['score']:.3f}   ADE {r['ade']:5.2f} m   "
          f"{end} at {r['n'] * cfg.dt:.1f} s")
if not any(r["at_fault"] or r["offroad"] for r in rolls.values()):
    print("  note: nobody failed here, so the whole 15 s is shown rather than a window.")

os.makedirs(os.path.dirname(os.path.abspath(A.out)) or ".", exist_ok=True)
info = animate(bank, idx, rolls, A.out, dt=cfg.dt, pre=None if A.full else A.pre, post=A.post,
               fps=A.fps)
info.update({"token": bank.meta[idx]["token"], "type": bank.meta[idx]["scenario_type"],
             "policies": {k: {m: v[m] for m in ("at_fault", "offroad", "score", "n")}
                          for k, v in rolls.items()}})
with open(os.path.splitext(A.out)[0] + ".json", "w") as f:
    json.dump(info, f, indent=1)
