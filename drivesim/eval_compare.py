"""Evaluate checkpoints on the same validation windows (train_rl's split) under the same conditions, so runs trained
with different code / obs layouts can be compared. --code picks the drivesim dir whose plantsim matches the checkpoint
(e.g. a worktree of the commit the run was trained with).
    python eval_compare.py --code ../../plant2_v4code/drivesim --ckpt ../runs/sim_v4/rl/rl_00500.pt --data ../datasets/sim_v5
    python eval_compare.py --code . --ckpt ../runs/sim_v5/rl/rl_00500.pt --data ../datasets/sim_v5 --chain both
Prints one JSON line per (chain setting): eval / eval_reactive / eval_snu / eval_snu_reactive + their mean score."""
import random
import numpy as np
import argparse
import inspect
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--sources", default="plant_snu")
ap.add_argument("--chain", default="off", choices=("off", "on", "both"))
ap.add_argument("--limit-eval", type=int, default=0, help="first N windows of each eval set (0: all; smoke tests)")
ap.add_argument("--device", default="cuda")
ap.add_argument("--eval-range-only", action="store_true")
A = ap.parse_args()
sys.path.insert(0, os.path.abspath(A.code))      # before this file's own dir: that plantsim wins

import torch  # noqa: E402
torch.manual_seed(0); np.random.seed(0); random.seed(0)   # fixed seeds: the report tables come from these scripts
import plantsim as P  # noqa: E402
from minisim import SimConfig  # noqa: E402
from minisim.data import load_subset  # noqa: E402

cfg = SimConfig()
toks = P.select_tokens(A.data, A.sources, 0)
if A.eval_range_only:
    toks = [t for t in toks if P.within_eval(t)]
tr, va = P.route_split(toks)                       # the same split as train_rl; load only the validation windows (RAM)
bank = load_subset(A.data, [toks[i] for i in (va or tr[-max(1, len(tr) // 20):])], cfg, device=A.device)
P.use_ego_size(bank)
va = P.moving_ids(bank, list(range(len(bank.tokens))))
sets = {"eval": [i for i in va if not P.is_snu(bank.tokens[i])], "eval_snu": [i for i in va if P.is_snu(bank.tokens[i])]}
if A.limit_eval:
    sets = {k: v[:A.limit_eval] for k, v in sets.items()}
actor = P.make_actor(A.device, A.ckpt)
has_chain = "chain" in inspect.signature(P.evaluate).parameters
CHAIN = dict(a_min=-11.0, a_max=3.2, tau=0.07, launch_dead=0.25, hold_v=0.05, k_gain_slow=0.965, k_slow_v=6.0,
             hard_brake=-5.0, tau_hard=0.15, tau_k=0.05)  # = plantsim.CHAIN (2026-12-01)
# (the old VecEnv clamps the executed accel at -8: the shim's full brake is -8, not -11)
SHIM = {"on": False}

if not has_chain:   # older plantsim: same chain as plantsim.PlantEnv._chain, spliced into its VecEnv.step calls
    _Vec, _place = P.VecEnv, P.PlantEnv._place

    class _ChainVec(_Vec):
        def step(self, u):
            if not SHIM["on"]:
                return _Vec.step(self, u)
            if getattr(self, "a_real", None) is None or len(self.a_real) != len(u):
                self.a_real, self.launch_t = torch.zeros_like(u[:, 0]), torch.zeros_like(u[:, 0])
                self.k_real = torch.zeros_like(u[:, 0])
            acs, dt = self.cfg.action.accel_scale, self.cfg.dt
            a = (u[:, 0] * acs).clamp(max=CHAIN["a_max"])
            a = torch.where(a <= CHAIN["hard_brake"], torch.full_like(a, CHAIN["a_min"]), a)
            rest = self.v < CHAIN["hold_v"]
            wait = rest & (a > 0) & (self.launch_t < CHAIN["launch_dead"] + CHAIN["hold_v"] / a.clamp(min=1e-3))
            self.launch_t = torch.where(rest & (a > 0), self.launch_t + dt, torch.zeros_like(a))
            tau = torch.where(a <= CHAIN["hard_brake"], CHAIN["tau_hard"], CHAIN["tau"])         # full brake builds slower
            lag = self.a_real + (torch.where(wait, torch.zeros_like(a), a) - self.a_real) * (dt / (tau + dt))
            self.a_real = torch.where(rest & (a > 0) & ~wait, a, lag)
            gain = torch.where(self.v < CHAIN["k_slow_v"], CHAIN["k_gain_slow"], 1.0)
            self.k_real = self.k_real + (u[:, 1] * gain - self.k_real) * (dt / (CHAIN["tau_k"] + dt))
            return _Vec.step(self, torch.stack([self.a_real / acs, self.k_real], 1))

    def _place_reset(self, env_idx, sc):   # ponytail: a_real starts at 0, not the expert's accel (a 0.1 s lag)
        out = _place(self, env_idx, sc)
        if getattr(self, "a_real", None) is not None:
            self.a_real[env_idx], self.launch_t[env_idx], self.k_real[env_idx] = 0.0, 0.0, 0.0
        return out

    P.VecEnv, P.PlantEnv._place = _ChainVec, _place_reset
for ch in ((False, True) if A.chain == "both" else (A.chain == "on",)):
    SHIM["on"] = ch
    kw = {"chain": ch} if has_chain else {}
    rec = {"ckpt": A.ckpt, "chain": ch, "n": {k: len(v) for k, v in sets.items()}}
    for k, ids in sets.items():
        if ids:
            rec[k] = P.evaluate(actor, bank, cfg, ids, **kw)
            rec[k + "_reactive"] = P.evaluate(actor, bank, cfg, ids, reactive=True, **kw)
    ks = [k for k in ("eval", "eval_reactive", "eval_snu", "eval_snu_reactive") if k in rec]
    rec["mean_score"] = sum(rec[k]["score"] for k in ks) / len(ks)
    print(json.dumps(rec), flush=True)
