"""The expert's own closed-loop score in minisim (12-06, the reference for the policies): the SNU sampling planner
(the GPU port, sampling_gpu.py via expert_guide.GpuExpertGuide) drives the same SNU validation windows under the same
conditions as plantsim.evaluate (logged start, safety projection, deploy chain with the launch threshold and grades,
log replay and reactive traffic). Its command goes through the go channel (go = +1 when it commands a > 0), as the
DAgger labels. Prints one JSON line: eval_snu / eval_snu_reactive (same metrics as train_rl's evals).

  python eval_expert.py --data ../datasets/sim_v12h [--eval-range-only] [--limit 0] [--batch 512]
"""
import random
import numpy as np
import argparse
import json

import torch

import plantsim as P
from expert_guide import GpuExpertGuide
from minisim import SimConfig
from minisim.data import load_subset

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--eval-range-only", action="store_true")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--batch", type=int, default=512)       # the hand-off bar (0.707) was measured with 512
ap.add_argument("--device", default="cuda")
A = ap.parse_args()
torch.manual_seed(0); np.random.seed(0); random.seed(0)   # fixed seeds: the report tables come from these scripts
cfg = SimConfig()
toks = P.select_tokens(A.data, "snu", 0)
if A.eval_range_only:
    toks = [t for t in toks if P.within_eval(t)]
_, va = P.route_split(toks)                            # the same split as train_rl / eval_compare
bank = load_subset(A.data, [toks[i] for i in va], cfg, device=A.device, verbose=False)
P.use_ego_size(bank)
ids = P.moving_ids(bank, list(range(len(bank.tokens))))
if A.limit:
    ids = ids[:A.limit]


@torch.no_grad()
def run(reactive):
    out = {}
    idt = torch.as_tensor(ids, device=bank.route.device)
    for a in range(0, len(idt), A.batch):
        sub = idt[a:a + A.batch]
        env = P.PlantEnv(bank, cfg, num_envs=len(sub), project=True, reactive_frac=1.0 if reactive else 0.0, chain=True)
        env.reset(sub)
        guide = GpuExpertGuide().attach(bank)             # one planner per batch size
        guide.reset(env, torch.arange(len(sub), device=env.device))
        alive = torch.ones(len(sub), dtype=torch.bool, device=env.device)
        while bool(alive.any()):
            lab, _ = guide.labels(env)
            u = torch.cat([lab, torch.where(lab[:, :1] > 0, 1.0, -1.0)], 1)
            _, _, _, info = env.step(u)
            if "episodes" in info:
                ep = info["episodes"]
                first = alive[ep["env_index"]]
                for k in ("score", "at_fault", "offroad", "collision", "progress_ratio", "goal"):
                    out.setdefault(k, []).append(ep[k][first].float().cpu())
                st = ep["goal"].bool() & ~ep["collision"].bool() & ~ep["offroad"].bool()
                out.setdefault("strict", []).append(st[first].float().cpu())
                alive[ep["env_index"][first]] = False
        print(f"  {'reactive' if reactive else 'replay'} {min(a + A.batch, len(idt))} / {len(idt)}", flush=True)
    return {k: float(torch.cat(v).mean()) for k, v in out.items()}


rec = {"expert": "sampling planner (GPU port)", "eval_range_only": A.eval_range_only, "n": len(ids),
       "eval_snu": run(False), "eval_snu_reactive": run(True)}
print(json.dumps(rec), flush=True)
