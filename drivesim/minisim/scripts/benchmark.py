#!/usr/bin/env python3
"""How many environment steps per second this machine manages.

    python scripts/benchmark.py --data $DATA --device cpu --envs 128,512,2048

Use it to pick ``--envs`` and a step budget for Task B before the lab: the last column is what a
PPO iteration costs, collection plus update, which is what the wall clock actually sees.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch   # noqa: E402

from minisim import ActorCritic, SimConfig, VecEnv   # noqa: E402
from minisim.data import load_subset, scenario_files   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--device", default="cpu")
ap.add_argument("--envs", default="128,512,2048")
ap.add_argument("--rollout", type=int, default=64)
ap.add_argument("--num", type=int, default=50, help="scenarios to load for the benchmark")
ap.add_argument("--passes", type=int, default=4)
ap.add_argument("--minibatches", type=int, default=8)
ap.add_argument("--threads", type=int, default=0)
A = ap.parse_args()
if A.threads:
    torch.set_num_threads(A.threads)

cfg = SimConfig()
toks = sorted(scenario_files(A.data))[:A.num]
bank = load_subset(A.data, toks, cfg, A.device, verbose=False)
model = ActorCritic.for_cfg(cfg).to(A.device)
print(f"device {A.device}   torch threads {torch.get_num_threads()}   {bank}")
print(f"\n{'envs':>7}{'collect':>12}{'update':>10}{'iteration':>12}{'steps/s':>12}"
      f"{'1 M steps':>12}")
print("-" * 65)

for E in [int(z) for z in A.envs.split(",")]:
    try:
        env = VecEnv(bank, cfg, num_envs=E, auto_reset=True, seed=0)
        obs = env.reset()
        for _ in range(3):
            obs, *_ = env.step(model.act(obs)[0])
        t0 = time.time()
        for _ in range(A.rollout):
            obs, *_ = env.step(model.act(obs)[0])
        t_collect = time.time() - t0

        batch = E * A.rollout
        mb = max(1, batch // A.minibatches)
        X = torch.randn(batch, obs.shape[1], device=A.device)
        Y = torch.randn(batch, 2, device=A.device).clamp(-1, 1)
        adv = torch.randn(batch, device=A.device)
        opt = torch.optim.Adam(model.parameters(), lr=3e-4)
        t0 = time.time()
        for _ in range(A.passes):
            for a in range(0, batch, mb):
                j = slice(a, a + mb)
                lp, ent, vp = model.evaluate(X[j], Y[j])
                loss = -(lp * adv[j]).mean() + 0.5 * (vp ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
        t_update = time.time() - t0

        it = t_collect + t_update
        print(f"{E:>7}{t_collect:>11.2f}s{t_update:>9.2f}s{it:>11.2f}s"
              f"{batch / it:>11.0f}{1e6 / (batch / it) / 60:>11.1f}m")
    except (RuntimeError, MemoryError) as e:
        print(f"{E:>7}   failed: {str(e).splitlines()[0][:48]}")

print("\n'1 M steps' is wall-clock minutes per million environment steps at that setting.")
