"""Parity of sampling_gpu.BatchedSamplingPlanner with the original SamplingPlanner (CPU, one per env) on minisim
states: SNU windows, envs driven by the original planner's own commands, both planners fed the same state every
decision. Prints the share of decisions where accel / curvature / stop agree, and the worst cases by CPU state.

  python test_sampling_gpu.py [--envs 48] [--decisions 40] [--device cpu]
"""
import argparse
import collections
import random

import numpy as np
import torch

import plantsim as P
from minisim import SimConfig
from minisim.data import load_subset
from sampling_gpu import ROOT, BatchedSamplingPlanner
from snu_taxi_sampling_planner.planner import SamplingPlanner, Params
from snu_taxi_sampling_planner.drivable import DrivableGrid

MAP_DIR = f"{ROOT}/snu_taxi_offline_route/snu_taxi_offline_map/assets/snu_upper_eng_v1_sp"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=48)
    ap.add_argument("--decisions", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data", default="../datasets/sim_v12h_eval")   # held-out windows shipped in data/repro (tools/smoke_test.sh unpacks them)
    ap.add_argument("--seed", type=int, default=0)
    A = ap.parse_args()
    random.seed(A.seed)
    cfg = SimConfig()
    toks = [t for t in P.select_tokens(A.data, "snu") if P.is_snu(t) and P.window_start(t) % 40 == 0]
    bank = load_subset(A.data, random.sample(toks, A.envs), cfg, verbose=False)
    P.use_ego_size(bank)
    n, M = A.envs, bank.agents.shape[1]
    env = P.PlantEnv(bank, cfg, num_envs=n, randomize=True, reactive_frac=0.5, chain=True, seed=A.seed)
    env.reset(torch.arange(n))
    grid = DrivableGrid.from_map_dir(MAP_DIR)
    cpu = [SamplingPlanner(Params(), grid) for _ in range(n)]
    gpu = BatchedSamplingPlanner(grid, n, M, device=A.device)
    org = np.array([p.meta["origin"][:2] for p in bank.procs])[env.sc.numpy()]
    routes = []
    for k in range(n):
        s = int(env.sc[k])
        r = bank.route[s, :int(bank.route_len[s])].numpy() + org[k]
        routes.append(np.stack([r[:, 0], -r[:, 1]], 1))
        cpu[k].set_route(routes[-1])
    gpu.reset(list(range(n)), routes)
    stats, by_state, alive = [], collections.defaultdict(list), np.ones(n, bool)
    for dec in range(A.decisions):
        ag, ok = env.agent_state()
        ag, ok = ag.numpy(), ok.numpy()
        asz, aty = bank.agents_size[env.sc].numpy(), bank.agents_type[env.sc].numpy()
        x, y, yaw, v = (t.numpy().astype(np.float64) for t in (env.x, env.y, env.yaw, env.v))
        now = env.t.numpy() * cfg.dt
        obj = np.zeros((n, M, 9))
        obj[..., 0] = np.arange(M)[None]
        obj[..., 1], obj[..., 2] = ag[..., 0] + org[:, None, 0], -(ag[..., 1] + org[:, None, 1])
        obj[..., 3], obj[..., 4], obj[..., 5] = -ag[..., 2], ag[..., 3], -ag[..., 4]
        obj[..., 6], obj[..., 7] = asz[..., 0], asz[..., 1]
        obj[..., 8] = np.where(aty == 1, 8, 0)
        ego = np.stack([x + org[:, 0], -(y + org[:, 1]), -yaw, v], 1)
        D = A.device
        a_g, k_g, s_g = gpu.plan(torch.tensor(ego, device=D), torch.tensor(obj, device=D), torch.tensor(ok, device=D),
                                 torch.tensor(now, dtype=torch.float64, device=D))
        a_g, k_g, s_g = a_g.cpu().numpy(), k_g.cpu().numpy(), s_g.cpu().numpy()
        u = np.zeros((n, 2), np.float32)
        for k in range(n):
            c = cpu[k].plan(tuple(ego[k]), obj[k][ok[k]], float(now[k]))
            stop = c.stop_request or c.path_xy is None
            a_c, k_c = (0.0, 0.0) if stop else (c.accel, c.curvature)
            if alive[k]:
                good = (stop == bool(s_g[k])) and abs(a_c - a_g[k]) < 0.05 and abs(k_c - k_g[k]) < 0.005
                stats.append(good)
                by_state[c.info.get("state", "?")].append((good, abs(a_c - a_g[k]), abs(k_c - k_g[k])))
            u[k] = (-1.0 if stop else np.clip(a_c / 8, -1, 1), 0.0 if stop else np.clip(-c.curvature / 0.46, -1, 1))
        _, _, _, info = env.step(torch.tensor(u))
        if "episodes" in info:
            alive[info["episodes"]["env_index"].numpy()] = False
        if not alive.any():
            break
    print(f"decisions compared {len(stats)}: agree {np.mean(stats):.3f}")
    for st, l in sorted(by_state.items(), key=lambda z: -len(z[1])):
        g, da, dk = zip(*l)
        print(f"  {st:20s} n {len(l):4d} agree {np.mean(g):.3f}  |da| p95 {np.percentile(da, 95):.3f}  |dk| p95 {np.percentile(dk, 95):.4f}")


if __name__ == "__main__":
    main()
