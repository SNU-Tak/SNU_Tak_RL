"""Side-by-side videos of policies on the same window, same clock, deploy chain on: one panel per --ckpt, the agents as
the env sees them (IDM-driven in --reactive), dashed outline = logged expert, star = goal. Picks windows from the
SNU validation set (train_rl's split): --pick fail_first = the first --ckpt fails and the last does not (the "BC
fails, RL ok" clip), last_fails = the last --ckpt fails (what is still broken), any.
    python render_compare.py --data ../datasets/sim_v5 --ckpt BC=../runs/sim_v5/bc/last.pt \
        --ckpt RL=../runs/sim_v5/rl/rl_00500.pt --reactive --pick fail_first --n 3 --out ../runs/sim_v5/videos
Also writes <out>/summary.json (per window outcome of every policy). MP4 needs ffmpeg on PATH or $FFMPEG (e.g. the
imageio_ffmpeg binary of the isaac_curobo env); else the PNG frames are kept."""
import argparse
import json
import os
import shutil
import subprocess

import numpy as np
import torch

import plantsim as P
from minisim import SimConfig
from minisim.data import load_subset
from minisim.viz import AGENT, INK, LOG_COLOUR, PALETTE, _corners, road_image

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--ckpt", action="append", required=True, help="name=path, in panel order")
ap.add_argument("--reactive", action="store_true")
ap.add_argument("--no-chain", action="store_true")
ap.add_argument("--pick", default="fail_first", choices=("fail_first", "last_fails", "any"))
ap.add_argument("--n", type=int, default=3)
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--limit", type=int, default=0, help="unused (kept for old command lines)")
ap.add_argument("--max-windows", type=int, default=0, help="random subset of the val windows to pick clips from")
ap.add_argument("--tokens", nargs="*", default=None, help="render exactly these windows (no picking)")
ap.add_argument("--dpi", type=int, default=100)
ap.add_argument("--english", action="store_true", help="outcome labels in English")
ap.add_argument("--gif", action="store_true", help="also write a GIF (Pillow, no ffmpeg needed)")
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)

cfg = SimConfig()
toks = [t for t in P.select_tokens(A.data, "snu", 0) if P.within_eval(t)]     # 12-07: SNU eval-range val windows only
_, va = P.route_split(toks)                                                     # (train_rl's split), loaded alone (RAM)
sel = [toks[i] for i in va]
if A.tokens:
    sel = list(A.tokens)
elif A.max_windows and len(sel) > A.max_windows:
    sel = sorted(np.random.default_rng(A.seed).choice(sel, A.max_windows, replace=False).tolist())
bank = load_subset(A.data, sel, cfg, device=A.device, verbose=False)
P.use_ego_size(bank)
ids = list(range(len(bank.tokens))) if A.tokens else P.moving_ids(bank, list(range(len(bank.tokens))))


@torch.no_grad()
def rollout(actor, ids):
    """Deterministic episodes from the logged start; per env: list of (x, y, yaw, v, agents (A, 5), valid (A,)) and
    the episode outcome."""
    actor.eval()
    env = P.PlantEnv(bank, cfg, num_envs=len(ids), reactive_frac=1.0 if A.reactive else 0.0, chain=not A.no_chain)
    obs, _ = env.reset(torch.as_tensor(ids, device=env.device))
    alive = torch.ones(len(ids), dtype=torch.bool, device=env.device)
    frames, res = [[] for _ in ids], [None] * len(ids)
    goals = env.goal_xy.cpu().numpy().copy()
    while bool(alive.any()):
        ag, av = env.agent_state()
        st = torch.stack([env.x, env.y, env.yaw, env.v], 1).cpu().numpy()
        ag, av = ag[..., :5].cpu().numpy(), av.cpu().numpy()
        for e in torch.nonzero(alive).flatten().tolist():
            frames[e].append((st[e], ag[e], av[e]))
        u, _ = actor.sample(torch.zeros(len(ids), P.act_dim(actor), device=env.device), obs["actor_observations"],
                            n_samples=len(ids))
        obs, _, _, info = env.step(u)
        if "episodes" in info:
            ep = info["episodes"]
            for j, e in enumerate(ep["env_index"].tolist()):
                if alive[e]:
                    res[e] = {k: float(ep[k][j]) for k in ("score", "at_fault", "offroad", "collision", "goal")}
                    alive[e] = False
    return frames, res, goals


names, runs = [], {}
for c in A.ckpt:
    name, path = c.split("=", 1)
    names.append(name)
    runs[name] = rollout(P.make_actor(A.device, path), ids)
fail = lambda r: r["at_fault"] > 0 or r["offroad"] > 0 or r["collision"] > 0 or r["goal"] < 1  # noqa: E731
summary = [{"token": bank.tokens[i], **{n: runs[n][1][k] for n in names}} for k, i in enumerate(ids)]
json.dump(summary, open(os.path.join(A.out, "summary.json"), "w"), indent=1)
first, last = names[0], names[-1]
cand = [k for k in range(len(ids)) if A.pick == "any"
        or (A.pick == "fail_first" and fail(runs[first][1][k]) and not fail(runs[last][1][k]))
        or (A.pick == "last_fails" and fail(runs[last][1][k]))]
rng = np.random.default_rng(A.seed)
torch.manual_seed(A.seed)
pick = sorted(rng.choice(cand, size=min(A.n, len(cand)), replace=False).tolist()) if cand else []
if A.tokens:                                       # repeated tokens = several random draws (fresh-spawn delay,
    pick = cand[:A.n] if cand else [0]              # reactive agents) of one scene; take the ones matching --pick
print(f"{len(ids)} SNU val windows, {len(cand)} match --pick {A.pick}; rendering {pick}")


def outcome(r):
    if A.english:
        return ("At-fault collision" if r["at_fault"] else "Collision" if r["collision"] else "Off-road" if r["offroad"] else
                "Goal reached" if r["goal"] else "Timeout")
    return ("과실 충돌" if r["at_fault"] else "충돌" if r["collision"] else "도로 이탈" if r["offroad"] else
            "목표 도달" if r["goal"] else "시간 초과")


def render(k):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon
    from minisim.fonts import setup_korean_font
    setup_korean_font()
    i = ids[k]
    p = bank.procs[i]
    img, ext = road_image(p)
    L, W = float(bank.ego_size[i, 0]), float(bank.ego_size[i, 1])
    sz = bank.agents_size[i].cpu().numpy()
    walker = (bank.agents_type[i] == 1).cpu().numpy()
    elog = bank.ego_log[i].cpu().numpy()
    goal = runs[names[-1]][2][k]
    T = max(len(runs[n][0][k]) for n in names)
    tmp = os.path.join(A.out, f"_frames_{k}")
    os.makedirs(tmp, exist_ok=True)
    fig, axs = plt.subplots(1, len(names), figsize=(6.4 * len(names), 5.2), dpi=A.dpi)
    axs = np.atleast_1d(axs)
    for t in range(T + 8):                                      # hold the last frame ~1.5 s
        for col, (ax, n) in enumerate(zip(axs, names)):
            fr, r = runs[n][0][k], runs[n][1][k]
            ended = t >= len(fr)
            (x, y, yaw, v), ag, av = fr[min(t, len(fr) - 1)]
            c = PALETTE[col % len(PALETTE)]
            ax.clear()
            ax.imshow(img, origin="lower", extent=ext, interpolation="nearest", zorder=0)
            for j in range(len(av)):
                if av[j] and walker[j]:                         # walkers: large bright discs (readable on a slide)
                    ax.add_patch(Circle((ag[j, 0], ag[j, 1]), 1.1, fc="#FF6A00", ec="black", lw=1.5, zorder=5))
                elif av[j]:
                    big = sz[j, 0] > 9
                    ax.add_patch(Polygon(_corners(ag[j, 0], ag[j, 1], ag[j, 2], sz[j, 0], sz[j, 1]), closed=True,
                                         fc="#8C7A5B" if big else AGENT, ec="white", lw=0.6, zorder=3))
            tl = min(t * 2, len(elog) - 1)                     # log at 0.1 s, decisions at 0.2 s
            ax.add_patch(Polygon(_corners(elog[tl, 0], elog[tl, 1], elog[tl, 2], L, W), closed=True, fill=False,
                                 ec=LOG_COLOUR, lw=1.4, ls=(0, (3, 2)), zorder=4))
            tr_ = np.array([f[0][:2] for f in fr[:min(t, len(fr) - 1) + 1]])
            ax.plot(tr_[:, 0], tr_[:, 1], color=c, lw=2.2, alpha=0.5, zorder=4)
            ax.add_patch(Polygon(_corners(x, y, yaw, L, W), closed=True, fc=c, ec="white", lw=1.0, zorder=6))
            ax.plot(goal[0], goal[1], marker="*", ms=16, color="#D4A017", mec="white", zorder=7)
            if ended and fail(r):
                ax.plot(x, y, marker="X", ms=20, color=c, mec="white", mew=1.8, zorder=8)
            ax.set_xlim(x - 28, x + 28)
            ax.set_ylim(y + 20, y - 20)                         # CARLA is left-handed: flip y, else right-hand
                                                                # traffic is drawn mirrored (driving on the left)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{n}   {min(t, len(fr) - 1) * 0.2:4.1f} s   {v * 3.6:4.1f} km/h"
                         + (f"   [{outcome(r)}]" if ended else ""), color=c if col else INK, fontsize=15)
        fig.tight_layout()
        fig.savefig(os.path.join(tmp, f"{t:04d}.png"))
    plt.close(fig)
    out = os.path.join(A.out, f"snu_{A.pick}_{k:03d}.mp4")
    if A.gif:                                                   # GIF for the report (5 fps = real time at 0.2 s)
        from PIL import Image
        fr = [Image.open(os.path.join(tmp, f"{t:04d}.png")).convert("P", palette=Image.ADAPTIVE)
              for t in range(T + 8)]
        fr[0].save(out[:-4] + ".gif", save_all=True, append_images=fr[1:], duration=200, loop=0, optimize=True)
    ff = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if ff:
        subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "5", "-i", os.path.join(tmp, "%04d.png"),
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", out], check=True)
        shutil.copy(os.path.join(tmp, f"{min(len(runs[last][0][k]), T) // 2:04d}.png"), out[:-4] + "_cover.png")
        shutil.rmtree(tmp)
    else:
        out = tmp
    print("wrote", out, {n: outcome(runs[n][1][k]) for n in names}, bank.tokens[i])


for k in pick:
    render(k)
