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
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

import plantsim as P
from minisim import SimConfig
from minisim.data import load_subset

ROOT = os.environ.get("SAMPLING_PLANNER_ROOT", "/home/ym/git_branch/snu_tak_org")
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--episodes", type=int, default=6000)
    ap.add_argument("--beta", type=float, default=0.3)
    ap.add_argument("--seg", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--window-stride", type=int, default=40)
    ap.add_argument("--reactive-frac", type=float, default=0.5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-windows", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    A = ap.parse_args()
    torch.manual_seed(A.seed)
    rng = np.random.default_rng(A.seed)
    pipes = []                                                  # fork the planner workers before the bank loads
    for _ in range(A.workers):                                  # (forked after, each touched a copy of it: OOM)
        a, b = mp.Pipe()
        mp.Process(target=worker, args=(b,), daemon=True).start()
        pipes.append(a)
    cfg = SimConfig()
    toks = P.select_tokens(A.data, "plant_snu")
    tr, _ = P.route_split(toks)                                 # training routes only (val stays held out)
    toks = [toks[i] for i in tr if P.is_snu(toks[i]) and P.window_start(toks[i]) % A.window_stride == 0]
    if A.max_windows and len(toks) > A.max_windows:              # RAM: a random subset (the bank is loaded whole)
        toks = sorted(rng.choice(toks, A.max_windows, replace=False).tolist())
    bank = load_subset(A.data, toks, cfg, device=A.device, verbose=False)
    P.use_ego_size(bank)
    origin = torch.tensor([p.meta["origin"][:2] for p in bank.procs], dtype=torch.float32, device=bank.route.device)
    print(f"{len(toks)} SNU training windows ({sum('+' in t for t in toks)} hard scenes)", flush=True)
    actor = P.make_actor(A.device, A.policy)
    actor.eval()
    dec_s = P.DECISION * cfg.dt
    seg_dec = max(1, int(round(A.seg / dec_s)))
    obs_buf, u_buf, tok_buf, drv_buf = [], [], [], []
    done_eps, t0 = 0, time.time()
    while done_eps < A.episodes:
        n = A.envs
        ids = torch.as_tensor(rng.integers(0, bank.S, n), device=bank.route.device)
        env = P.PlantEnv(bank, cfg, num_envs=n, project=True, randomize=True, reactive_frac=A.reactive_frac,
                         chain=True, seed=int(rng.integers(1 << 30)))
        obs, _ = env.reset(ids)
        sc = env.sc.cpu().numpy()
        org = origin[env.sc].cpu().numpy()
        for w, p in enumerate(pipes):                           # slot = env index; worker w owns slots w::workers
            items = []
            for k in range(w, n, A.workers):
                r = bank.route[sc[k], :int(bank.route_len[sc[k]])].cpu().numpy() + org[k]
                items.append((k, np.stack([r[:, 0], -r[:, 1]], 1)))
            p.send(("reset", items))
        for p in pipes:
            p.recv()
        alive = np.ones(n, bool)
        expert = rng.random(n) < A.beta
        dec = 0
        while alive.any():
            if dec % seg_dec == 0:
                expert = rng.random(n) < A.beta
            ag, ok = env.agent_state()
            ag, ok = ag.cpu().numpy(), ok.cpu().numpy()
            asz = bank.agents_size[env.sc].cpu().numpy()
            aty = bank.agents_type[env.sc].cpu().numpy()
            x, y, yaw, v = (t.cpu().numpy() for t in (env.x, env.y, env.yaw, env.v))
            tsim = env.t.cpu().numpy() * cfg.dt
            for w, p in enumerate(pipes):
                items = []
                for k in range(w, n, A.workers):
                    if not alive[k]:
                        continue
                    j = np.nonzero(ok[k])[0]
                    o = np.zeros((len(j), 9))
                    o[:, 0] = j
                    o[:, 1], o[:, 2] = ag[k, j, 0] + org[k, 0], -(ag[k, j, 1] + org[k, 1])
                    o[:, 3], o[:, 4], o[:, 5] = -ag[k, j, 2], ag[k, j, 3], -ag[k, j, 4]
                    o[:, 6], o[:, 7] = asz[k, j, 0], asz[k, j, 1]
                    o[:, 8] = np.where(aty[k, j] == 1, 8, 0)
                    items.append((k, (x[k] + org[k, 0], -(y[k] + org[k, 1]), -yaw[k], v[k]), o, float(tsim[k])))
                p.send(("plan", items))
            lab = np.zeros((n, 2), np.float32)
            for w, p in enumerate(pipes):
                ks = [k for k in range(w, n, A.workers) if alive[k]]
                for k, u in zip(ks, p.recv()):
                    lab[k] = u
            with torch.no_grad():
                u_pol, _ = actor.sample(torch.zeros(n, 2, device=env.device), obs["actor_observations"], n_samples=n)
            u_lab = torch.as_tensor(lab, device=env.device)
            ex = torch.as_tensor(expert, device=env.device)[:, None]
            m = alive
            obs_buf.append(obs["actor_observations"][torch.as_tensor(m, device=env.device)].cpu())
            u_buf.append(u_lab[torch.as_tensor(m, device=env.device)].cpu())
            tok_buf += [toks[s] for s in sc[m]]
            drv_buf.append(torch.as_tensor(expert[m]))
            obs, _, _, info = env.step(torch.where(ex, u_lab, u_pol.clamp(-1, 1)))
            if "episodes" in info:
                for k in info["episodes"]["env_index"].cpu().numpy():
                    if alive[k]:
                        alive[k] = False
                        done_eps += 1
            dec += 1
        print(f"  {done_eps} episodes, {sum(len(u) for u in u_buf)} samples, {time.time() - t0:.0f} s", flush=True)
    for p in pipes:
        p.send(None)
    torch.save({"obs": torch.cat(obs_buf), "u": torch.cat(u_buf), "tokens": tok_buf, "expert_drove": torch.cat(drv_buf),
                "policy": A.policy, "beta": A.beta}, A.out)
    print(f"wrote {A.out}: {sum(len(u) for u in u_buf)} samples from {done_eps} episodes")


if __name__ == "__main__":
    mp.set_start_method("fork")
    main()
