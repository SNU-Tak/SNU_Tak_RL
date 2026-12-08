"""DAgger in minisim (ours, 2026-12-06): the policy drives SNU windows (hard scenes too), the SNU sampling planner
(the CARLA expert, github.com/SNU-Tak/snu_taxi_sampling_planner) labels every decision.

Per episode the driver switches every --seg s: the expert with probability --beta, else the policy (states the
policy reaches, and recoveries from them). Every decision of every live env yields one sample: the actor observation
(plant_obs, BEV key included) and the expert's command in the policy's action frame [a / 8, kappa / 0.46]
(kappa_policy = -kappa_map; stop_request -> a = -8). train_bc.py --dagger mixes the samples into its batches.

Frames: minisim windows are origin-shifted CARLA coordinates; the planner works in the offline map frame
(x, -y_carla) of the campus, so SNU windows only. One planner per env slot (it keeps state: escape timers, the
previous path), spread over --workers processes.

  python dagger_minisim.py --data ../datasets/sim_v12h --policy ../runs/sim_v12/bc/best.pt --out ../runs/sim_v12/dagger_r1.pt
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import plantsim as P
from minisim import SimConfig
from minisim.data import load_subset

ROOT = os.environ.get("SAMPLING_PLANNER_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "snu_taxi"))
MAP_DIR = f"{ROOT}/snu_taxi_offline_route/snu_taxi_offline_map/assets/snu_upper_eng_v1_sp"   # = the eval's map_dir


def worker(conn):
    sys.path[:0] = [f"{ROOT}/snu_taxi_sampling_planner", f"{ROOT}/snu_taxi_actuation"]
    from snu_taxi_sampling_planner.planner import SamplingPlanner, Params
    from snu_taxi_sampling_planner.drivable import DrivableGrid
    grid = DrivableGrid.from_map_dir(MAP_DIR)
    planners = {}
    while True:
        msg = conn.recv()
        if msg is None:
            return
        kind, items = msg
        if kind == "reset":                                     # [(slot, route map-frame (R, 2))]
            for slot, route in items:
                sp = SamplingPlanner(Params(v_nom=5.56), grid)
                sp.set_route(route)
                planners[slot] = sp
            conn.send(None)
        else:                                                   # [(slot, ego (x, y, yaw, v) map, objects (n, 9), t)]
            out = []
            for slot, ego, objs, t in items:
                c = planners[slot].plan(tuple(ego), objs, t)
                if c.stop_request or c.path_xy is None:
                    out.append((-1.0, 0.0 if c.path_xy is None else float(np.clip(-c.curvature / 0.46, -1, 1))))
                else:
                    out.append((float(np.clip(c.accel / 8.0, -1, 1)), float(np.clip(-c.curvature / 0.46, -1, 1))))
            conn.send(out)


def main():
    """GPU version (12-06): the batched planner port labels (expert_guide.GpuExpertGuide, sampling_gpu.py), and the
    labels carry the go channel when the policy has it: go = +1 when the planner commands a > 0 (at rest: it would
    launch, at its planned +1.5 m/s^2), else -1. The planner's command is the label at rest too - the logged-motion
    BC labels are ~0 there (CARLA's launch delay), which is why the go channel exists."""
    from expert_guide import GpuExpertGuide
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--episodes", type=int, default=6000)
    ap.add_argument("--beta", type=float, default=0.3)
    ap.add_argument("--seg", type=float, default=3.0)
    ap.add_argument("--window-stride", type=int, default=40)
    ap.add_argument("--reactive-frac", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-windows", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--brake-cand", type=float, default=0.0)
    ap.add_argument("--brake-stay", type=float, default=0.0)
    ap.add_argument("--brake-crawl", type=float, default=-1.0)
    ap.add_argument("--eval-range-only", action="store_true", help="hard scenes beyond the eval set out (plantsim.within_eval)")
    ap.add_argument("--drop-tokens", default="", help="JSON list of tokens to leave out (e.g. hard scenes the expert fails)")
    A = ap.parse_args()
    torch.manual_seed(A.seed)
    P.BRAKE_CAND = A.brake_cand or P.BRAKE_CAND             # more stop-and-stay leads (12-07, the eval's D3: overtake)
    P.BRAKE_STAY = A.brake_stay or P.BRAKE_STAY
    P.BRAKE_CRAWL = P.BRAKE_CRAWL if A.brake_crawl < 0 else A.brake_crawl
    rng = np.random.default_rng(A.seed)
    cfg = SimConfig()
    toks = P.select_tokens(A.data, "snu")
    tr, _ = P.route_split(toks)                                 # training routes only (val stays held out)
    if A.eval_range_only or A.drop_tokens:                      # split first: the same routes as train_rl's split
        drop = set(json.load(open(A.drop_tokens))) if A.drop_tokens else set()
        tr = [i for i in tr if (not A.eval_range_only or P.within_eval(toks[i])) and toks[i] not in drop]
    toks = [toks[i] for i in tr if P.window_start(toks[i]) % A.window_stride == 0]
    if A.max_windows and len(toks) > A.max_windows:
        toks = sorted(rng.choice(toks, A.max_windows, replace=False).tolist())
    bank = load_subset(A.data, toks, cfg, device=A.device, verbose=False)
    P.use_ego_size(bank)
    print(f"{len(toks)} SNU training windows ({sum('+' in t for t in toks)} hard scenes)", flush=True)
    actor = P.make_actor(A.device, A.policy)
    actor.eval()
    D = P.act_dim(actor)
    guide = GpuExpertGuide().attach(bank)
    seg_dec = max(1, int(round(A.seg / (P.DECISION * cfg.dt))))
    obs_buf, u_buf, tok_buf, drv_buf = [], [], [], []
    done_eps, t0 = 0, time.time()
    while done_eps < A.episodes:
        n = A.envs
        ids = torch.as_tensor(rng.integers(0, bank.S, n), device=bank.route.device)
        env = P.PlantEnv(bank, cfg, num_envs=n, project=True, randomize=True, reactive_frac=A.reactive_frac,
                         chain=True, seed=int(rng.integers(1 << 30)))
        obs, _ = env.reset(ids)
        guide.reset(env, torch.arange(n, device=env.device))
        sc = env.sc.cpu().numpy()
        alive = torch.ones(n, dtype=torch.bool, device=env.device)
        expert = torch.as_tensor(rng.random(n) < A.beta, device=env.device)
        dec = 0
        while bool(alive.any()):
            if dec % seg_dec == 0:
                expert = torch.as_tensor(rng.random(n) < A.beta, device=env.device)
            lab, _ = guide.labels(env)                          # (n, 2): [a / 8 (-1: stop), -kappa / 0.46]
            if D == 3:
                lab = torch.cat([lab, torch.where(lab[:, :1] > 0, 1.0, -1.0)], 1)
            with torch.no_grad():
                u_pol, _ = actor.sample(torch.zeros(n, D, device=env.device), obs["actor_observations"], n_samples=n)
            m = alive
            obs_buf.append(obs["actor_observations"][m].cpu())
            u_buf.append(lab[m].cpu())
            tok_buf += [toks[s] for s in sc[m.cpu().numpy()]]
            drv_buf.append(expert[m].cpu())
            obs, _, _, info = env.step(torch.where(expert[:, None], lab, u_pol.clamp(-1, 1)))
            if "episodes" in info:
                k = info["episodes"]["env_index"]
                done_eps += int(alive[k].sum())
                alive[k] = False
            dec += 1
        print(f"  {done_eps} episodes, {sum(len(u) for u in u_buf)} samples, {time.time() - t0:.0f} s", flush=True)
    torch.save({"obs": torch.cat(obs_buf), "u": torch.cat(u_buf), "tokens": tok_buf, "expert_drove": torch.cat(drv_buf),
                "policy": A.policy, "beta": A.beta}, A.out)
    print(f"wrote {A.out}: {sum(len(u) for u in u_buf)} samples from {done_eps} episodes")


if __name__ == "__main__":
    main()
