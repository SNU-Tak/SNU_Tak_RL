#!/usr/bin/env python3
"""Behaviour cloning on the training logs.

    python scripts/train_bc.py --data $DATA --split $SPLIT --out $RUNS/bc.pt

Writes the checkpoint and, beside it, ``<out stem>.log.json``: one line per pass over the data
with the training loss and the validation MSE. The validation MSE at the end of training is the
number Task A asks you to record.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch   # noqa: E402

from minisim import ActorCritic, SimConfig   # noqa: E402
from minisim.bc import build_dataset, evaluate_open_loop, train_bc   # noqa: E402
from minisim.data import dataset_seed, load_subset, read_split, subset_from   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--split", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--num-train", type=int, default=-1, help="training scenarios (-1: all)")
ap.add_argument("--val-num", type=int, default=200, help="test scenarios used for validation")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--batch", type=int, default=1024)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--layers", type=int, default=3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=0)
A = ap.parse_args()
if A.threads:
    torch.set_num_threads(A.threads)
torch.manual_seed(A.seed)

cfg = SimConfig()
split = read_split(A.split)
train_toks = subset_from(split["train"], A.num_train, 0)
val_toks = sorted(split["test"])[:A.val_num]
data_seed = dataset_seed(split, A.data)
print(f"BC on {len(train_toks)} training scenarios, validating on {len(val_toks)} test scenarios"
      + (f"; dataset seed {data_seed}" if data_seed is not None else ""))

t0 = time.time()
tr = load_subset(A.data, train_toks, cfg, "cpu", verbose=False)
va = load_subset(A.data, val_toks, cfg, "cpu", verbose=False)
Xtr, Ytr, _, _ = build_dataset(tr, range(tr.S), cfg)
Xva, Yva, _, _ = build_dataset(va, range(va.S), cfg)
print(f"  {len(Xtr):,} training states ({tr.S} x {tr.T - 1}), {len(Xva):,} validation states"
      f"   [{time.time() - t0:.0f}s]")

model = ActorCritic.for_cfg(cfg, hidden=A.hidden, layers=A.layers)
hist = train_bc(model, Xtr, Ytr, Xva, Yva, epochs=A.epochs, batch=A.batch, lr=A.lr, seed=A.seed)
final = evaluate_open_loop(model, Xva, Yva)

os.makedirs(os.path.dirname(os.path.abspath(A.out)) or ".", exist_ok=True)
model.save(A.out, sim_cfg=cfg, extra={"kind": "bc", "train_tokens": train_toks,
                                      "n_train_states": int(len(Xtr)), "epochs": A.epochs,
                                      "val_mse": final, "data_seed": data_seed})
log_path = os.path.splitext(A.out)[0] + ".log.json"
hist["data_seed"] = data_seed
hist["train_tokens"] = train_toks
hist["val_tokens"] = val_toks
hist["minutes"] = (time.time() - t0) / 60
with open(log_path, "w") as f:
    json.dump(hist, f, indent=1)

print("\nvalidation MSE (normalised actions)")
print(f"  total {final['mse']:.5f}   acceleration {final['mse_accel']:.5f}   "
      f"curvature {final['mse_curv']:.5f}")
print(f"saved {A.out} and {log_path}  ({hist['minutes']:.1f} min)")
