"""Failure analysis (12-07): strict / at_fault / collision / offroad / goal per scene category (logged window or hard
scene type: onc, bus, busgo, walk, walkstop, xcar, cross) on the SNU eval-range validation windows, for a policy
checkpoint or the expert (--ckpt expert: the sampling planner via the go channel, as eval_expert.py). Mean of log
replay and reactive traffic. Also counts episodes the expert solves but the policy fails (when given --vs-expert).

  python eval_by_cat.py --data ../datasets/sim_v12h --ckpt ../runs/sim_v13e/rl/rl_00150.pt [--out x.json]
"""
import random
import numpy as np
import argparse
import collections
import json
import re

import torch

import plantsim as P
from expert_guide import GpuExpertGuide
from minisim import SimConfig
from minisim.data import load_subset

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--ckpt", required=True, help="checkpoint path or 'expert'")
ap.add_argument("--batch", type=int, default=512)
ap.add_argument("--device", default="cuda")
ap.add_argument("--out", default="")
ap.add_argument("--split", default="val", choices=("val", "train"))
ap.add_argument("--hard-only", action="store_true", help="hard-scene windows only (expert filter, 12-07)")
ap.add_argument("--modes", default="replay,reactive")
ap.add_argument("--max-windows", type=int, default=0)
A = ap.parse_args()
torch.manual_seed(0); np.random.seed(0); random.seed(0)   # fixed seeds: the report tables come from these scripts
cfg = SimConfig()
toks = [t for t in P.select_tokens(A.data, "snu", 0) if P.within_eval(t)]
tr, va = P.route_split(toks)
sel = [toks[i] for i in (va if A.split == "val" else tr)]
if A.hard_only:
    sel = [t for t in sel if "+" in t]
if A.split == "train":                                  # the RL pool's windows (train_rl --window-stride 40)
    sel = [t for t in sel if P.window_start(t) % 40 == 0]
if A.max_windows:
    sel = sel[:A.max_windows]
bank = load_subset(A.data, sel, cfg, device=A.device, verbose=False)
P.use_ego_size(bank)
ids = P.moving_ids(bank, list(range(len(bank.tokens)))) if A.split == "val" else list(range(len(bank.tokens)))
actor = None if A.ckpt == "expert" else P.make_actor(A.device, A.ckpt)
if actor is not None:
    actor.eval()


def cat(tok):
    m = re.search(r"__\d{4}\+([a-z]+)", tok)
    return m.group(1) if m else "log"


@torch.no_grad()
def run(reactive):
    res = {}
    idt = torch.as_tensor(ids, device=bank.route.device)
    for a in range(0, len(idt), A.batch):
        sub = idt[a:a + A.batch]
        env = P.PlantEnv(bank, cfg, num_envs=len(sub), project=True, reactive_frac=1.0 if reactive else 0.0, chain=True)
        obs, _ = env.reset(sub)
        guide = None
        if actor is None:
            guide = GpuExpertGuide().attach(bank)
            guide.reset(env, torch.arange(len(sub), device=env.device))
        alive = torch.ones(len(sub), dtype=torch.bool, device=env.device)
        while bool(alive.any()):
            if actor is None:
                lab, _ = guide.labels(env)
                u = torch.cat([lab, torch.where(lab[:, :1] > 0, 1.0, -1.0)], 1)
            else:
                u, _ = actor.sample(torch.zeros(len(sub), P.act_dim(actor), device=env.device),
                                    obs["actor_observations"], n_samples=len(sub))
            obs, _, _, info = env.step(u)
            if "episodes" in info:
                ep = info["episodes"]
                for j, k in enumerate(ep["env_index"].tolist()):
                    if not alive[k]:
                        continue
                    alive[k] = False
                    st = bool(ep["goal"][j]) and not bool(ep["collision"][j]) and not bool(ep["offroad"][j])
                    res[int(sub[k])] = dict(strict=float(st), goal=float(ep["goal"][j]), at_fault=float(ep["at_fault"][j]),
                                            collision=float(ep["collision"][j]), offroad=float(ep["offroad"][j]))
    return res


per = {m: run(m == "reactive") for m in A.modes.split(",")}
by = collections.defaultdict(lambda: collections.defaultdict(list))
for mode, res in per.items():
    for i, r in res.items():
        c = cat(bank.tokens[i])
        for k, v in r.items():
            by[c][k].append(v)
            by["ALL"][k].append(v)
table = {c: {"n": len(d["strict"]) // len(per), **{k: round(sum(v) / len(v), 3) for k, v in d.items()}} for c, d in by.items()}
for c in sorted(table, key=lambda c: -table[c]["n"]):
    print(c, table[c], flush=True)
if A.out:
    json.dump({"ckpt": A.ckpt, "table": table,
               "episodes": {m: {bank.tokens[i]: r for i, r in res.items()} for m, res in per.items()}}, open(A.out, "w"))
