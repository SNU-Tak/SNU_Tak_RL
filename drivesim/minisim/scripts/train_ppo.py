#!/usr/bin/env python3
"""PPO in closed loop on the training scenarios.

    python minisim/scripts/train_ppo.py --data data --split data/split.json --num-train 50 \
        --envs 512 --steps 15e6 --eval-every 20 --out runs/ppo50.pt     # Task B
    python minisim/scripts/train_ppo.py --data data --split data/split.json --num-train -1 \
        --envs 512 --steps 15e6 --eval-every 20 --out runs/ppo1000.pt   # Task C

By default the run is bounded by ``--steps`` alone, so every machine covers the same ground and the
the nominal environment-step budget is held fixed. Runtime depends on hardware. Add ``--time-limit-min N`` to cap the wall clock as well, in
which case the run stops at whichever limit arrives first. Either way the learning rate decays
towards the limit it will reach, so a run cut short still ends with an annealed policy rather than
in the middle of its decay.

``--num-train -1`` trains on every training scenario; that is the PPO-1000 run. Give it the same
``--steps`` as the Task B run, so the only thing separating the two is how many distinct scenarios
each one saw.

Every ``--eval-every`` iterations the deterministic policy is scored on the training scenarios
(``train``) and on the test set (``eval``); that pair of curves is the figure Task B asks for.

Two extras, for the optional task:
    --init $RUNS/bc.pt          start from the behaviour-cloned policy
    --critic-warmup 10          train only the critic for the first 10 iterations
    --bc-coef 20 --bc-num -1    keep a behaviour-cloning loss on logged states during RL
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
from minisim.bc import build_dataset   # noqa: E402
from minisim.data import dataset_seed, load_subset, read_split, subset_from   # noqa: E402
from minisim.ppo import train_ppo   # noqa: E402
from minisim.rollout import run_episodes, torch_policy   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--split", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--num-train", type=int, default=50, help="training scenarios (-1: all of them)")
ap.add_argument("--envs", type=int, default=512, help="simulators stepped at once")
ap.add_argument("--rollout", type=int, default=64, help="steps per simulator per batch")
ap.add_argument("--steps", type=float, default=15e6, help="environment-step budget")
ap.add_argument("--time-limit-min", type=float, default=0.0,
                help="wall-clock budget in minutes; 0 (the default) removes it, so --steps alone "
                     "decides and every machine covers the same ground")
ap.add_argument("--eval-every", type=int, default=10, help="iterations between evaluations")
ap.add_argument("--eval-num", type=int, default=-1, help="test scenarios per evaluation (-1: all)")
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--passes", type=int, default=4)
ap.add_argument("--minibatches", type=int, default=8)
ap.add_argument("--gamma", type=float, default=0.99)
ap.add_argument("--lam", type=float, default=0.95)
ap.add_argument("--clip", type=float, default=0.2)
ap.add_argument("--init", default="", help="start from this checkpoint")
ap.add_argument("--critic-warmup", type=int, default=0)
ap.add_argument("--bc-coef", type=float, default=0.0)
ap.add_argument("--bc-num", type=int, default=0, help="scenarios for the BC loss (-1: all training)")
ap.add_argument("--device", default="cpu")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=0)
A = ap.parse_args()
if A.threads:
    torch.set_num_threads(A.threads)

cfg = SimConfig()
split = read_split(A.split)
train_toks = subset_from(split["train"], A.num_train, 0)
test_toks = sorted(split["test"])
if A.eval_num >= 0:
    test_toks = test_toks[:A.eval_num]
data_seed = dataset_seed(split, A.data)
print(f"PPO on {len(train_toks)} training scenarios; evaluating on {len(test_toks)} test scenarios"
      + (f"; dataset seed {data_seed}" if data_seed is not None else ""))

tr = load_subset(A.data, train_toks, cfg, A.device, verbose=False)
te = load_subset(A.data, test_toks, cfg, A.device, verbose=False)

model = None
if A.init:
    model, ck = ActorCritic.load(A.init, device=A.device)
    print(f"  starting from {A.init}")

bc_data = None
if A.bc_coef > 0:
    bc_toks = subset_from(split["train"], A.bc_num, 0)
    print(f"  BC loss on logged states of {len(bc_toks)} scenarios, weight {A.bc_coef}")
    bcb = load_subset(A.data, bc_toks, cfg, A.device, verbose=False)
    Xb, Yb, _, _ = build_dataset(bcb, range(bcb.S), cfg)
    bc_data = (Xb, Yb)
    del bcb

ids_tr, ids_te = np.arange(tr.S), np.arange(te.S)


def evaluate(model_):
    fn = torch_policy(model_)
    out = {}
    for key, bank, ids in (("train", tr, ids_tr), ("eval", te, ids_te)):
        r = run_episodes(bank, fn, ids, cfg)
        out[key] = {m: round(float(np.mean(r[m])), 4)
                    for m in ("score", "at_fault", "offroad", "progress_ratio", "ade")}
    return out


t0 = time.time()
model, hist = train_ppo(tr, cfg, model=model, envs=A.envs, rollout=A.rollout,
                        total_steps=int(A.steps), time_limit_min=A.time_limit_min or None,
                        gamma=A.gamma, lam=A.lam, clip=A.clip, passes=A.passes,
                        minibatches=A.minibatches, lr=A.lr, critic_warmup=A.critic_warmup,
                        bc_data=bc_data, bc_coef=A.bc_coef, eval_every=A.eval_every,
                        eval_fn=evaluate, seed=A.seed, verbose=True)

os.makedirs(os.path.dirname(os.path.abspath(A.out)) or ".", exist_ok=True)
model.save(A.out, sim_cfg=cfg, extra={"kind": "ppo", "train_tokens": train_toks,
                                      "num_train": A.num_train, "steps": hist["steps_total"],
                                      "minutes": hist["minutes"], "init": A.init,
                                      "bc_coef": A.bc_coef, "data_seed": data_seed})
hist["data_seed"] = data_seed
hist["train_tokens"] = train_toks
hist["test_tokens"] = test_toks
log_path = os.path.splitext(A.out)[0] + ".log.json"
with open(log_path, "w") as f:
    json.dump(hist, f)

print(f"\n{hist['iters_run']} iterations, {hist['steps_total'] / 1e6:.2f} M steps, "
      f"{hist['minutes']:.1f} min")
fin = evaluate(model)
for key, label in (("train", f"{len(train_toks)} training scenarios"),
                   ("eval", f"{len(test_toks)} test scenarios")):
    f_ = fin[key]
    print(f"  {label:28s} score {f_['score']:.3f}   at-fault {100 * f_['at_fault']:.1f}%   "
          f"off-road {100 * f_['offroad']:.1f}%   ADE {f_['ade']:.2f} m")
print(f"saved {A.out} and {log_path}")
