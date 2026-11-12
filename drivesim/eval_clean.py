#!/usr/bin/env python3
"""Fair closed-loop comparison on the validation routes, windows where the expert drives >= 5 m:
expert (its own logged actions through the same 5 Hz env + projection) and any number of checkpoints.

    python eval_clean.py --data ../datasets/sim_v1 --ckpt bc15k=../runs/sim_v1/bc/bc_015000.pt ... \
        --json ../reports/extra.json
"""
import argparse
import json
import os

import torch

import plantsim as P
from minisim import SimConfig
from minisim.data import load_subset, scenario_files

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--ckpt", action="append", default=[], help="name=path")
ap.add_argument("--num", type=int, default=512)
ap.add_argument("--device", default="cuda")
ap.add_argument("--json", default="")
A = ap.parse_args()

cfg = SimConfig()
toks = sorted(scenario_files(A.data))
import zlib  # noqa: E402
val = [t for t in toks if zlib.crc32(t.rsplit("__", 1)[0].encode()) % 1000 < 50]   # = plantsim.route_split
bank = load_subset(A.data, val, cfg, device=A.device, verbose=False)
ids = P.moving_ids(bank, range(bank.S))[:A.num]
print(f"{len(ids)} validation windows where the expert drives")


class Expert:
    """Looks like a PolicyFlow actor to P.evaluate, returns the logged action of the env it is driving."""
    env = None

    def eval(self):
        pass

    def train(self):
        pass

    def sample(self, x0, obs, n_samples):
        return P.expert_u(bank, Expert.env.sc, Expert.env.t, cfg), None


_orig_init = P.PlantEnv.__init__


def _hook(self, *a, **k):
    _orig_init(self, *a, **k)
    Expert.env = self


P.PlantEnv.__init__ = _hook
res = {"expert": P.evaluate(Expert(), bank, cfg, ids, project=True)}
for spec in A.ckpt:
    name, path = spec.split("=", 1)
    res[name] = P.evaluate(P.make_actor(A.device, path), bank, cfg, ids, project=True)
for k, v in res.items():
    print(k, {m: round(x, 3) for m, x in v.items()})
if A.json:
    old = json.load(open(A.json)) if os.path.exists(A.json) else {}
    old.setdefault("clean_eval", {}).update(res)
    old["n_windows"] = len(toks)
    json.dump(old, open(A.json, "w"), indent=1)
