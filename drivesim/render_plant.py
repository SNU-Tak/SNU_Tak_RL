#!/usr/bin/env python3
"""Side-by-side driving videos of plantsim policies (e.g. BC vs RL) in the same scenario, reactive or replay agents.

    CUDA_VISIBLE_DEVICES="" python render_plant.py --data ../datasets/sim_v3 \
        --ckpt BC=../runs/sim_v3/bc/last.pt --ckpt RL=../runs/sim_v3/rl8/rl_00350.pt --out ../runs/sim_v3/videos

Scenes are picked automatically from the moving validation windows: one where the first policy collides and the last
does not, one where the last policy fails, one that needs an avoidance / lane change (expert > 1.5 m off the planner
route) and one with a pedestrian close to the expert. One frame per 0.2 s decision, played in real time (5 fps).
Drawn: drivable area, planner route (grey), goal (star), agents (vehicles blue, pedestrians orange, static grey;
IDM-driven in reactive mode), the logged expert (dashed), the policy's ego (coloured) with its trail.
"""
import argparse
import os

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

import plantsim as P  # noqa: E402
from minisim import SimConfig  # noqa: E402
from minisim.data import load_subset  # noqa: E402

COLS = ["#d1495b", "#2e86ab", "#3bb273", "#7768ae"]
TYPE_COL = {0: "#5b7db1", 1: "#f18f01", 2: "#f18f01", 3: "#8d8d8d"}


def corners(x, y, yaw, L, W):
    c, s = np.cos(yaw), np.sin(yaw)
    d = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]])
    return np.stack([x + d[:, 0] * c - d[:, 1] * s, y + d[:, 0] * s + d[:, 1] * c], 1)


@torch.no_grad()
def rollout(actor, bank, cfg, ids, reactive, chain=False, goal_end=False):
    """Deterministic episodes from the logged start; per decision: ego, agents, flags. Returns list per scenario."""
    actor.eval()                                          # no dropout: same as P.evaluate
    env = P.PlantEnv(bank, cfg, num_envs=len(ids), project=True, reactive_frac=1.0 if reactive else 0.0, chain=chain)
    obs, _ = env.reset(torch.as_tensor(ids))
    env.keep_final = True                                 # draw the state the episode ended in (the contact)
    if goal_end:                                          # goal = the window's last logged pose: the whole 15 s
        sc, T = env.sc, bank.T - 1
        env.goal_xy[:] = bank.ego_log[sc, T, :2]
        env.goal_s[:] = bank.ego_s[sc, T]
        env.goal_d0[:] = (env.goal_s - env.s).clamp(min=5.0)
        env.phi[:] = -((env.goal_s - env.s).clamp(min=0.0) / env.goal_d0)
        env.goal[:] = False
        obs = env._obs_dict()
    n = len(ids)
    rec = [dict(ego=[], ag=[], av=[], v=[], hit=None, why="") for _ in range(n)]
    alive = np.ones(n, bool)
    goal = env.goal_xy.numpy().copy()

    def snap():
        ag, av = env.agent_state()
        for k in np.nonzero(alive)[0]:
            rec[k]["ego"].append([float(env.x[k]), float(env.y[k]), float(env.yaw[k])])
            rec[k]["v"].append(float(env.v[k]))
            rec[k]["ag"].append(ag[k].numpy().copy())
            rec[k]["av"].append(av[k].numpy().copy())
    snap()
    while alive.any():
        u, _ = actor.sample(torch.zeros(n, P.act_dim(actor)), obs["actor_observations"], n_samples=n)
        obs, r, term, info = env.step(u)
        if "episodes" in info:
            e = info["episodes"]
            for j, k in enumerate(e["env_index"].tolist()):
                if alive[k]:
                    snap_k = (bool(e["collision"][j]), bool(e["at_fault"][j]), bool(e["offroad"][j]))
                    rec[k]["hit"] = snap_k
                    rec[k]["why"] = ("at-fault collision" if snap_k[1] else "collision" if snap_k[0]
                                     else "off-road" if snap_k[2] else "")
                    rec[k]["score"] = float(e["score"][j])
                    if "final_ego" in e:                  # the last frame = the end state, not 0.2 s before it
                        fe = e["final_ego"][j]
                        rec[k]["ego"].append([float(fe[0]), float(fe[1]), float(fe[2])])
                        rec[k]["v"].append(float(fe[3]))
                        rec[k]["ag"].append(e["final_ag"][j].numpy().copy())
                        rec[k]["av"].append(e["final_av"][j].numpy().copy())
                    alive[k] = False
        snap()
    for k in range(n):
        rec[k]["goal"] = goal[k]
    return rec


def render(bank, i, recs, names, out, title):
    p = bank.procs[i]
    drv = p.drivable.astype(np.uint8)
    H, W = drv.shape
    ox, oy, res = p.raster_origin[0], p.raster_origin[1], p.raster_res
    ext = [ox, ox + W * res, oy, oy + H * res]
    route = bank.route[i, :int(bank.route_len[i])].cpu().numpy()
    L, Wd = float(bank.ego_size[i, 0]), float(bank.ego_size[i, 1])
    asz = bank.agents_size[i].cpu().numpy()
    aty = bank.agents_type[i].cpu().numpy()
    log = bank.ego_log[i].cpu().numpy()
    bev = getattr(p, "bev", None)                     # scenario.bev_classes: 3 solid marking, 4 white broken
    mark = None
    if bev is not None and bev.shape == drv.shape:
        mark = np.zeros((H, W, 4), np.float32)
        mark[bev == 3] = (0.85, 0.55, 0.0, 1.0)           # solid (centre line / edge): orange
        mark[bev == 4] = (0.25, 0.25, 0.25, 1.0)          # white broken: dark grey
    T = max(len(r["ego"]) for r in recs)
    fig, axs = plt.subplots(1, len(recs), figsize=(6.4 * len(recs), 5.2), dpi=100)
    axs = np.atleast_1d(axs)
    vw = None
    for f in range(T + 5):
        for ax, r, name, col in zip(axs, recs, names, COLS):
            ax.clear()
            k = min(f, len(r["ego"]) - 1)
            ex, ey, eyaw = r["ego"][k]
            ax.imshow(np.where(drv, 0.93, 0.72), cmap="gray", vmin=0, vmax=1, origin="lower", extent=ext)
            if mark is not None:                          # lane markings as the policy's BEV sees them
                ax.imshow(mark, origin="lower", extent=ext, interpolation="nearest", zorder=0.5)
            ax.plot(route[:, 0], route[:, 1], color="#9a9a9a", lw=2.5, alpha=0.8, zorder=1)
            ax.plot(*r["goal"], marker="*", ms=16, color="#f6c90e", mec="k", zorder=5)
            ag, av = r["ag"][k], r["av"][k]
            for j in np.nonzero(av)[0]:
                ax.add_patch(Polygon(corners(ag[j, 0], ag[j, 1], ag[j, 2], asz[j, 0], asz[j, 1]),
                                     fc=TYPE_COL.get(int(aty[j]), "#5b7db1"), ec="white", lw=0.6, zorder=3))
            tl = min(2 * k, p.T - 1)                      # evaluation starts at the logged start; 2 sim steps / decision
            ax.add_patch(Polygon(corners(*log[tl, :3], L, Wd), fill=False, ec="k", lw=1.2, ls="--", zorder=4))
            tr = np.array(r["ego"][:k + 1])
            ax.plot(tr[:, 0], tr[:, 1], color=col, lw=2, alpha=0.6, zorder=4)
            ax.add_patch(Polygon(corners(ex, ey, eyaw, L, Wd), fc=col, ec="k", lw=1.0, zorder=6))
            ax.set_xlim(ex - 30, ex + 30)
            ax.set_ylim(ey + 20, ey - 20)          # CARLA/Unreal is left-handed (y points down in a top view):
            #                                         flipping y shows right-hand traffic as in the CARLA view
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            end = k == len(r["ego"]) - 1 and r["why"]
            txt = f"{name}   t={0.2 * k:4.1f}s   v={r['v'][k] * 3.6:5.1f} km/h"
            if end:
                txt += f"   {r['why'].upper()}"
                ax.plot(ex, ey, marker="X", ms=24, color="red", mec="white", mew=2, zorder=8)
            ax.set_title(txt, fontsize=10, color="red" if end else "black")
        fig.suptitle(title, fontsize=10)
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        if vw is None:
            vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 5, (img.shape[1], img.shape[0]))
        vw.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    vw.release()
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="name=path (first and last are compared)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reactive", type=int, default=1)
    ap.add_argument("--chain", type=int, default=1, help="deploy control chain (as the RL eval)")
    ap.add_argument("--goal-end", type=int, default=0, help="goal at the window's last logged pose (longer videos)")
    ap.add_argument("--empty", type=int, default=0, help="remove every other agent (empty road: lane following only)")
    ap.add_argument("--tokens", nargs="*", default=None, help="render these scenario tokens instead of auto-picking")
    ap.add_argument("--sources", default="plant", choices=("plant", "plant_snu", "all"))
    ap.add_argument("--subset", default="all", choices=("all", "plant", "snu"), help="auto-pick among these windows only")
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    cfg = SimConfig()
    toks = P.select_tokens(A.data, A.sources)
    _, va = P.route_split(toks)
    bank = load_subset(A.data, [toks[i] for i in va], cfg, verbose=False)
    P.use_ego_size(bank)
    if A.empty:
        bank.agents_valid[:] = False
    ids = P.moving_ids(bank, range(bank.S)) if not A.tokens else [bank.tokens.index(t) for t in A.tokens]
    if A.subset != "all" and not A.tokens:
        ids = [i for i in ids if P.is_snu(bank.tokens[i]) == (A.subset == "snu")]
    names, recs = [], []
    for spec in A.ckpt:
        name, path = spec.split("=", 1)
        names.append(name)
        recs.append(rollout(P.make_actor("cpu", path), bank, cfg, ids, bool(A.reactive), bool(A.chain), bool(A.goal_end)))
        bad = sum(1 for r in recs[-1] if r["why"])
        print(f"{name}: {bad} / {len(ids)} episodes failed", flush=True)
    picks = {}
    if A.tokens:
        picks = {f"win{ids[n]:03d}": n for n in range(len(ids))}
    else:
        first, last = recs[0], recs[-1]
        cand = [n for n in range(len(ids)) if first[n]["why"] and not last[n]["why"]]
        if cand:
            picks["first_fails_last_ok"] = cand[0]
        cand = [n for n in range(len(ids)) if last[n]["why"]]
        if cand:
            picks["last_fails"] = cand[0]
        lat = bank.ego_lat.abs().amax(1).cpu().numpy()
        cand = [n for n in range(len(ids)) if lat[ids[n]] > 1.5]
        if cand:
            picks["avoidance"] = cand[0]
        ped = [n for n in range(len(ids)) if ((bank.agents_type[ids[n]] == 1) & bank.agents_valid[ids[n]].any(1)).any()]
        if ped:
            picks["pedestrian"] = ped[0]
    for tag, n in picks.items():
        i = ids[n]
        tok = bank.tokens[i]
        mode = "reactive agents" if A.reactive else "log replay"
        title = f"{tag}  |  {tok}  |  {mode}  |  dashed = logged expert, star = goal, grey = planner route"
        out = os.path.join(A.out, f"{tag}.mp4")
        render(bank, i, [r[n] for r in recs], names, out, title)
        outcome = " / ".join(f"{nm}: {r[n]['why'] or 'ok'}" for nm, r in zip(names, recs))
        print(f"{tag}: {out}  ({outcome})", flush=True)


if __name__ == "__main__":
    main()
