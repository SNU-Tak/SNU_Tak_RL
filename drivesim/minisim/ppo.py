"""Proximal policy optimisation with a clipped objective.

Collect ``rollout`` steps in ``envs`` simulators at once, compute generalised advantages, then take
a few passes of minibatch gradient steps on the clipped objective before collecting again. The
critic's least-squares loss is minimised together with the negative of that objective.

Two options exist for the lab's optional task:
  ``critic_warmup``  train only the critic for the first few iterations, so that the first policy
                     updates do not use a random value function;
  ``bc_coef``        add a behaviour-cloning loss on logged states, which keeps the policy near the
                     expert while it learns from outcomes.
"""
import time

import numpy as np
import torch

from .env import VecEnv
from .policy import ActorCritic

MAX_BC_ROWS = 120_000           # cap on the auxiliary BC dataset, to stay within laptop memory


def _lr_fraction(steps, total_steps, elapsed, time_limit_s):
    """How far the run is through the first limit it will reach, in [0, 1]."""
    f = steps / total_steps if total_steps else 0.0
    if time_limit_s:
        f = max(f, elapsed / time_limit_s)
    return min(1.0, max(0.0, f))


def train_ppo(bank, cfg, model=None, envs=256, rollout=64, total_steps=4_000_000,
              time_limit_min=None, gamma=0.99, lam=0.95, clip=0.2, passes=4, minibatches=8,
              lr=3e-4, vf_coef=0.5, ent_coef=0.0, max_grad_norm=0.5, critic_warmup=0,
              bc_data=None, bc_coef=0.0, bc_batch=1024, eval_every=10, eval_fn=None,
              scenario_ids=None, seed=0, verbose=True):
    dev = bank.route.device
    torch.manual_seed(seed)
    if model is None:
        model = ActorCritic.for_cfg(cfg)
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    env = VecEnv(bank, cfg, num_envs=envs, scenario_ids=scenario_ids, auto_reset=True, seed=seed)
    obs = env.reset()

    batch = envs * rollout
    mb = max(1, batch // minibatches)
    time_limit_s = time_limit_min * 60 if time_limit_min else None
    total_iters_planned = max(1, int(total_steps // batch))
    hist = {"iter": [], "steps": [], "time": [], "ep_score": [], "ep_at_fault": [],
            "ep_offroad": [], "std": [], "loss_pi": [], "loss_v": [], "entropy": [],
            "approx_kl": [], "clip_frac": [], "lr": [], "eval": [],
            "hparams": {"envs": envs, "rollout": rollout, "batch": batch, "gamma": gamma,
                        "lam": lam, "clip": clip, "passes": passes, "minibatches": minibatches,
                        "lr": lr, "vf_coef": vf_coef, "ent_coef": ent_coef,
                        "max_grad_norm": max_grad_norm, "init_std": model.hparams["init_std"],
                        "critic_warmup": critic_warmup, "bc_coef": bc_coef,
                        "total_steps": int(total_steps), "time_limit_min": time_limit_min,
                        "planned_iters": total_iters_planned, "seed": seed}}

    if bc_data is not None and bc_coef > 0:
        Xb, Yb = bc_data
        if len(Xb) > MAX_BC_ROWS:
            j = torch.randperm(len(Xb), generator=torch.Generator().manual_seed(0))[:MAX_BC_ROWS]
            Xb, Yb = Xb[j], Yb[j]
        hist["hparams"]["bc_rows"] = int(len(Xb))
    else:
        Xb = Yb = None

    D = obs.shape[1]
    b_obs = torch.zeros(rollout, envs, D, device=dev)
    b_act = torch.zeros(rollout, envs, 2, device=dev)
    b_logp = torch.zeros(rollout, envs, device=dev)
    b_val = torch.zeros(rollout, envs, device=dev)
    b_rew = torch.zeros(rollout, envs, device=dev)
    b_done = torch.zeros(rollout, envs, device=dev)

    steps = 0
    t0 = time.time()
    it = 0
    g = torch.Generator().manual_seed(seed + 1)
    while True:
        elapsed = time.time() - t0
        if steps >= total_steps or (time_limit_s and elapsed >= time_limit_s):
            break
        it += 1
        frac = _lr_fraction(steps, total_steps, elapsed, time_limit_s)
        lr_now = lr * (1.0 - frac)
        for grp in opt.param_groups:
            grp["lr"] = lr_now

        # ---------------------------------------------------------------- collect
        ep_s, ep_f, ep_o = [], [], []
        for n in range(rollout):
            b_obs[n] = obs
            a, lp, vl = model.act(obs)
            b_act[n], b_logp[n], b_val[n] = a, lp, vl
            obs, r, done, info = env.step(a.clamp(-1.0, 1.0))
            b_rew[n] = r
            b_done[n] = done.to(torch.float32)
            if "episode" in info:
                ep = info["episode"]
                ep_s.append(ep["score"].cpu().numpy())
                ep_f.append(ep["at_fault"].cpu().numpy())
                ep_o.append(ep["offroad"].cpu().numpy())
        steps += batch

        # ---------------------------------------------------------------- advantages
        with torch.no_grad():
            last_val = model.value(obs)
        adv = torch.zeros_like(b_rew)
        running = torch.zeros(envs, device=dev)
        for n in reversed(range(rollout)):
            nv = last_val if n == rollout - 1 else b_val[n + 1]
            nonterm = 1.0 - b_done[n]
            delta = b_rew[n] + gamma * nv * nonterm - b_val[n]
            running = delta + gamma * lam * nonterm * running
            adv[n] = running
        ret = adv + b_val

        f_obs = b_obs.reshape(-1, D)
        f_act = b_act.reshape(-1, 2)
        f_logp = b_logp.reshape(-1)
        f_adv = adv.reshape(-1)
        f_ret = ret.reshape(-1)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

        # ---------------------------------------------------------------- update
        stats = {"loss_pi": 0.0, "loss_v": 0.0, "entropy": 0.0, "approx_kl": 0.0,
                 "clip_frac": 0.0, "n": 0}
        policy_frozen = it <= critic_warmup
        for _ in range(passes):
            perm = torch.randperm(batch, generator=g).to(dev)
            for a_ in range(0, batch, mb):
                j = perm[a_:a_ + mb]
                lp, ent, vpred = model.evaluate(f_obs[j], f_act[j])
                ratio = (lp - f_logp[j]).exp()
                un = ratio * f_adv[j]
                cl = ratio.clamp(1 - clip, 1 + clip) * f_adv[j]
                loss_pi = -torch.min(un, cl).mean()
                loss_v = ((vpred - f_ret[j]) ** 2).mean()
                loss = vf_coef * loss_v - ent_coef * ent.mean()
                if not policy_frozen:
                    loss = loss + loss_pi
                if Xb is not None:
                    k = torch.randint(len(Xb), (min(bc_batch, len(Xb)),), generator=g).to(dev)
                    loss = loss + bc_coef * ((model.mean(Xb[k]) - Yb[k]) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                opt.step()
                with torch.no_grad():
                    stats["loss_pi"] += float(loss_pi)
                    stats["loss_v"] += float(loss_v)
                    stats["entropy"] += float(ent.mean())
                    stats["approx_kl"] += float((f_logp[j] - lp).mean())
                    stats["clip_frac"] += float(((ratio - 1).abs() > clip).float().mean())
                    stats["n"] += 1

        # ---------------------------------------------------------------- log
        nrm = max(1, stats["n"])
        hist["iter"].append(it)
        hist["steps"].append(steps)
        hist["time"].append(round(time.time() - t0, 2))
        hist["std"].append(float(model.log_std.detach().exp().mean()))
        hist["lr"].append(lr_now)
        for k in ("loss_pi", "loss_v", "entropy", "approx_kl", "clip_frac"):
            hist[k].append(stats[k] / nrm)
        cat = lambda L: float(np.concatenate(L).mean()) if L else float("nan")
        hist["ep_score"].append(cat(ep_s))
        hist["ep_at_fault"].append(cat(ep_f))
        hist["ep_offroad"].append(cat(ep_o))
        if verbose:
            print(f"  it {it:4d}  {steps / 1e6:6.2f}M  {hist['time'][-1] / 60:5.1f}min  "
                  f"score {hist['ep_score'][-1]:.3f}  at-fault {hist['ep_at_fault'][-1]:.3f}  "
                  f"off-road {hist['ep_offroad'][-1]:.3f}  std {hist['std'][-1]:.3f}  "
                  f"lr {lr_now:.2e}")
        if eval_fn is not None and eval_every and it % eval_every == 0:
            ev = eval_fn(model)
            hist["eval"].append([steps, it, ev])
            if verbose:
                parts = "  ".join(f"{k} score {v['score']:.3f} at-fault {v['at_fault']:.3f}"
                                  for k, v in ev.items())
                print(f"    eval  {parts}")

    hist["iters_run"] = it
    hist["steps_total"] = steps
    hist["minutes"] = (time.time() - t0) / 60
    return model, hist
