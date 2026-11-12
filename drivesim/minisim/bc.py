"""Behaviour cloning: least squares on (observation, expert action) pairs taken from the logs.

The dataset is built at logged states only. States reached by the learned policy are not
collected into this supervised training dataset.
"""
import time

import numpy as np
import torch

from .obs import build_obs


def build_dataset(bank, ids, cfg, chunk=250):
    """(X, Y, scenario index, step index) for every logged state of the given scenarios.

    X is the observation at the logged state, Y the expert's action there, normalised to [-1, 1].
    """
    ids = np.asarray(list(ids), dtype=np.int64)
    dev = bank.route.device
    scale = torch.tensor([cfg.action.accel_scale, cfg.action.curv_scale], device=dev)
    Xs, Ys, Ss, Ts = [], [], [], []
    for a in range(0, len(ids), chunk):
        sub = torch.as_tensor(ids[a:a + chunk], dtype=torch.long, device=dev)
        for t in range(bank.T - 1):
            tt = torch.full_like(sub, t)
            Xs.append(build_obs(bank, sub,
                                bank.ego_log[sub, t, 0], bank.ego_log[sub, t, 1],
                                bank.ego_log[sub, t, 2], bank.ego_log[sub, t, 3],
                                bank.ego_s[sub, t], bank.ego_lat[sub, t], tt, cfg))
            Ys.append((bank.expert_act[sub, t] / scale).clamp(-1.0, 1.0))
            Ss.append(sub.clone())
            Ts.append(tt)
    return torch.cat(Xs), torch.cat(Ys), torch.cat(Ss), torch.cat(Ts)


def evaluate_open_loop(model, X, Y, batch=8192):
    """Validation MSE on logged states: the total, and one component per action."""
    model.eval()
    se = torch.zeros(2, dtype=torch.float64)
    with torch.no_grad():
        for a in range(0, len(X), batch):
            p = model.mean(X[a:a + batch])
            se += ((p - Y[a:a + batch]) ** 2).sum(0).double().cpu()
    n = max(1, len(X))
    accel, curv = (se / n).tolist()
    return {"mse": 0.5 * (accel + curv), "mse_accel": accel, "mse_curv": curv}


def train_bc(model, Xtr, Ytr, Xva, Yva, epochs=30, batch=1024, lr=1e-3, seed=0, log_every=1,
             verbose=True):
    """Plain Adam on the MSE. Returns the log the lab reads: one line per pass over the data."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist = {"train": [], "val": [], "n_train": int(len(Xtr)), "n_val": int(len(Xva)),
            "epochs": int(epochs), "batch": int(batch), "lr": float(lr)}
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        tot, nb = 0.0, 0
        for a in range(0, len(Xtr), batch):
            j = perm[a:a + batch]
            loss = ((model.mean(Xtr[j]) - Ytr[j]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.detach().item()
            nb += 1
        sched.step()
        v = evaluate_open_loop(model, Xva, Yva)
        hist["train"].append({"epoch": ep + 1, "loss": tot / max(1, nb),
                              "time": round(time.time() - t0, 1)})
        hist["val"].append({"epoch": ep + 1, **{k: float(f"{x:.6f}") for k, x in v.items()}})
        if verbose and ((ep + 1) % log_every == 0 or ep == epochs - 1):
            print(f"  epoch {ep + 1:3d}/{epochs}  train {tot / max(1, nb):.5f}  "
                  f"val {v['mse']:.5f}  (accel {v['mse_accel']:.5f}, curv {v['mse_curv']:.5f})")
    hist["val_final"] = hist["val"][-1]
    return hist
