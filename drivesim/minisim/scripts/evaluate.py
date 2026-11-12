#!/usr/bin/env python3
"""Evaluate one or more policies in closed loop, optionally resetting to the log every k steps.

    python scripts/evaluate.py --data $DATA --split $SPLIT --subset test \
        --policy $RUNS/bc.pt --reset-every 1,10,50,0 --out $RUNS/eval_a.json

    python scripts/evaluate.py --data $DATA --split $SPLIT --subset train --num 50 \
        --policy $RUNS/bc.pt --policy $RUNS/ppo50.pt --out $RUNS/eval_b_train.json

``--reset-every`` takes a comma-separated list: 1 is open loop (every prediction starts from a
logged state), 0 is closed loop (never reset). ``--policy expert`` replays the expert's own
actions, which is the upper bound the simulator itself allows.

Each number is a mean over scenarios with a 95% bootstrap interval. The JSON also keeps the
per-scenario values, which is what ``list_failures.py`` reads.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch   # noqa: E402

from minisim import ActorCritic, SimConfig   # noqa: E402
from minisim.data import build_dataset_tokens, dataset_seed, load_subset, read_split   # noqa: E402
from minisim.rollout import expert_policy, run_episodes, summarize, torch_policy   # noqa: E402

METRICS = ("score", "at_fault", "offroad", "collision", "progress_ratio", "ade", "max_abs_lat",
           "return", "length")

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--split", required=True)
ap.add_argument("--subset", default="test", choices=("train", "test", "all"))
ap.add_argument("--num", type=int, default=-1, help="use only the first N of the subset (-1: all)")
ap.add_argument("--policy", action="append", default=[],
                help="a .pt checkpoint, or 'expert'; repeat for several")
ap.add_argument("--reset-every", default="0", help="comma-separated k values; 1 open loop, 0 closed")
ap.add_argument("--out", default="")
ap.add_argument("--threads", type=int, default=0)
A = ap.parse_args()
if A.threads:
    torch.set_num_threads(A.threads)
if not A.policy:
    raise SystemExit("give at least one --policy (a .pt checkpoint, or 'expert')")

ks = [int(z) for z in A.reset_every.split(",")]
cfg = SimConfig()
split = read_split(A.split)
toks = build_dataset_tokens(split, A.subset, A.num)
seed = dataset_seed(split, A.data)
print(f"{len(toks)} scenarios from the {A.subset} set"
      + (f", dataset seed {seed}" if seed is not None else ""))
bank = load_subset(A.data, toks, cfg, "cpu", verbose=False)
ids = np.arange(bank.S)

policies = {}
for spec in A.policy:
    if spec == "expert":
        policies["expert"] = (expert_policy, cfg, spec)
        continue
    name = os.path.splitext(os.path.basename(spec))[0]
    m, ck = ActorCritic.load(spec)
    m.eval()
    # Every team generates its own scenarios now, so a checkpoint and a dataset can be from
    # different worlds -- which produces a table that looks fine and means nothing.
    pol_seed = (ck.get("extra") or {}).get("data_seed")
    if seed is not None and pol_seed is not None and pol_seed != seed:
        print(f"  WARNING  {spec} was trained on dataset seed {pol_seed}, and this is seed {seed}.")
        print("           Its numbers below are not comparable with the others. Retrain it on "
              "this dataset.")
    policies[name] = (torch_policy(m), SimConfig.from_dict(ck["sim_cfg"]), spec)

out = {"data": A.data, "split": A.split, "subset": A.subset, "num": A.num, "data_seed": seed,
       "tokens": [m["token"] for m in bank.meta],
       "scenario_types": [m["scenario_type"] for m in bank.meta],
       "reset_every": ks, "policies": {}}

for name, (fn, pcfg, spec) in policies.items():
    out["policies"][name] = {"path": spec, "k": {}}
    for k in ks:
        t0 = time.time()
        res = run_episodes(bank, fn, ids, pcfg, reset_every=k or None)
        s = summarize(res)
        out["policies"][name]["k"][str(k)] = {
            "summary": {m: [round(v, 4) for v in s[m]] for m in METRICS},
            "per_scenario": {m: [round(float(z), 4) for z in res[m]] for m in METRICS},
            "seconds": round(time.time() - t0, 1)}

label = {1: "k=1 (open loop)", 0: "k=0 (closed loop)"}
for k in ks:
    print(f"\n{label.get(k, f'reset every k={k} steps')}")
    head = ("policy".ljust(14) + "score".rjust(9) + "at-fault".rjust(11) + "off-road".rjust(11)
            + "collision".rjust(11) + "progress".rjust(10) + "ADE [m]".rjust(10))
    print("  " + head)
    print("  " + "-" * len(head))
    for name in policies:
        s = out["policies"][name]["k"][str(k)]["summary"]
        print("  " + name.ljust(14)
              + f"{s['score'][0]:.3f}".rjust(9)
              + f"{100 * s['at_fault'][0]:.1f}%".rjust(11)
              + f"{100 * s['offroad'][0]:.1f}%".rjust(11)
              + f"{100 * s['collision'][0]:.1f}%".rjust(11)
              + f"{s['progress_ratio'][0]:.3f}".rjust(10)
              + f"{s['ade'][0]:.2f}".rjust(10))
    for name in policies:
        a = out["policies"][name]["k"][str(k)]["summary"]["at_fault"]
        print(f"    {name}: at-fault {100 * a[0]:.1f}% "
              f"[{100 * a[1]:.1f}, {100 * a[2]:.1f}] (95% bootstrap)")

if A.out:
    os.makedirs(os.path.dirname(os.path.abspath(A.out)) or ".", exist_ok=True)
    with open(A.out, "w") as f:
        json.dump(out, f)
    print(f"\nwrote {A.out}")
