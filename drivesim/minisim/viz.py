"""Drawing: a scenario, and animated rollouts side by side.

``scripts/render.py`` uses this to produce the video the lab asks every team to hand in. GIF is
written directly with Pillow and always works; MP4 needs ffmpeg on the path.
"""
import math
import os
import shutil

import numpy as np

from .geometry import box_corners
from .rollout import run_episodes
from .fonts import setup_korean_font

PALETTE = ["#5252C8", "#1F8F5F", "#A0479F", "#C0661A"]
LOG_COLOUR = "#555555"
ROAD = (0.86, 0.86, 0.86)
BAND = (0.93, 0.93, 0.93)
AGENT = (0.62, 0.68, 0.78)
INK = "#1E2233"


def _policy_label(name):
    """화면 표시명만 번역하고 정책 식별자는 그대로 유지합니다."""
    return {"expert": "전문가", "bc": "행동모방(BC)",
            "ppo50": "강화학습(PPO-50)", "ppo1000": "강화학습(PPO-1000)"}.get(name, name)


def _corners(x, y, yaw, L, W):
    import torch
    return box_corners(*(torch.tensor(float(v)) for v in (x, y, yaw, L, W))).numpy()


def road_image(proc):
    """The drivable raster as an RGB image, plus its extent, for ``imshow``."""
    H, W = proc.raster.shape
    ox, oy = proc.raster_origin
    img = np.ones((H, W, 3))
    img[(proc.raster & 3) == 1] = BAND
    img[(proc.raster & 3) == 2] = ROAD
    return img, [ox, ox + W * proc.raster_res, oy, oy + H * proc.raster_res]


def draw_scene(ax, bank, i, t, egos, radius=30.0, center=None, log_ghost=True, title=None,
               lane_lw=0.8):
    """One still frame: road, lanes, agents, the logged ego as a dashed outline, then ``egos``.

    ``egos`` is a list of (x, y, yaw, colour).
    """
    setup_korean_font()
    p = bank.procs[i]
    img, ext = road_image(p)
    ax.imshow(img, origin="lower", extent=ext, interpolation="nearest", zorder=0)
    if p.lanes is not None:
        for ln, n in zip(p.lanes, p.lanes_len):
            ax.plot(ln[:n, 0], ln[:n, 1], color="white", lw=lane_lw, ls=(0, (5, 5)), zorder=1)
    from matplotlib.patches import Polygon
    ag = bank.agents[i].cpu().numpy()
    av = bank.agents_valid[i].cpu().numpy()
    sz = bank.agents_size[i].cpu().numpy()
    L, Wd = float(p.ego_size[0]), float(p.ego_size[1])
    tt = min(t, p.T - 1)
    for j in range(ag.shape[0]):
        if av[j, tt]:
            ax.add_patch(Polygon(_corners(ag[j, tt, 0], ag[j, tt, 1], ag[j, tt, 2], sz[j, 0], sz[j, 1]),
                                 closed=True, fc=AGENT, ec="white", lw=0.6, zorder=3))
    if log_ghost:
        e = p.ego_kin[tt]
        ax.add_patch(Polygon(_corners(e[0], e[1], e[2], L, Wd), closed=True, fill=False,
                             ec=LOG_COLOUR, lw=1.2, ls=(0, (3, 2)), zorder=4))
    for (x, y, yaw, col) in egos:
        ax.add_patch(Polygon(_corners(x, y, yaw, L, Wd), closed=True, fc=col, ec="white",
                             lw=0.8, zorder=6))
    cx, cy = center if center is not None else (p.ego_kin[tt, 0], p.ego_kin[tt, 1])
    ax.set_xlim(cx - radius, cx + radius)
    ax.set_ylim(cy - radius * 0.62, cy + radius * 0.62)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9, color=INK)


def rollouts_for(bank, i, policies, cfg_by_name):
    """Run one recorded episode per policy on scenario ``i``."""
    out = {}
    for name, (fn, pcfg) in policies.items():
        r = run_episodes(bank, fn, [i], pcfg, record=True)
        out[name] = {"traj": r["traj"][0], "n": int(r["length"][0]),
                     "at_fault": bool(r["at_fault"][0]), "offroad": bool(r["offroad"][0]),
                     "collision": bool(r["collision"][0]), "score": float(r["score"][0]),
                     "ade": float(r["ade"][0])}
    return out


def animate(bank, i, rolls, out_path, dt=0.1, pre=None, post=2.5, half_w=26.0, ahead=8.0,
            panel=(760, 460), fps=10, hold=1.5, verbose=True):
    """Write a GIF (or MP4, with ffmpeg) with one panel per policy on the same clock.

    A panel whose episode ended freezes at that step, which is what the simulator does.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle
    from PIL import Image

    setup_korean_font()

    p = bank.procs[i]
    names = list(rolls)
    ends = [rolls[k]["n"] for k in names if rolls[k]["at_fault"] or rolls[k]["offroad"]]
    if ends:
        focus = min(ends)                       # the window sits around the first failure
        t0 = 0 if pre is None else max(0, int(round(focus - pre / dt)))
        t1 = min(p.T - 1, int(round(focus + post / dt)))
    else:
        t0, t1 = 0, p.T - 1                     # nothing failed: show the whole episode, not its tail
    frames_t = list(range(t0, t1 + 1)) + [t1] * int(hold * fps)

    W_PX, H_PX = panel[0] * len(names), panel[1]
    half_h = half_w * H_PX / panel[0]
    img, ext = road_image(p)
    L, Wd = float(p.ego_size[0]), float(p.ego_size[1])
    ag = bank.agents[i].cpu().numpy()
    av = bank.agents_valid[i].cpu().numpy()
    sz = bank.agents_size[i].cpu().numpy()

    fig = plt.figure(figsize=(W_PX / 100, H_PX / 100), dpi=100, facecolor="white")
    panels = []
    for col, name in enumerate(names):
        c = PALETTE[col % len(PALETTE)] if name != "expert" else LOG_COLOUR
        ax = fig.add_axes([col / len(names) + (0.002 if col else 0), 0,
                           1 / len(names) - 0.002, 1])
        ax.imshow(img, origin="lower", extent=ext, interpolation="nearest", zorder=0)
        if p.lanes is not None:
            for ln, n in zip(p.lanes, p.lanes_len):
                ax.plot(ln[:n, 0], ln[:n, 1], color="white", lw=1.4, ls=(0, (6, 6)), zorder=1)
        P = {"ax": ax, "name": name, "colour": c,
             "agents": [ax.add_patch(Polygon(np.zeros((4, 2)), closed=True, fc=AGENT, ec="white",
                                             lw=0.8, zorder=3)) for _ in range(ag.shape[0])],
             "ghost": ax.add_patch(Polygon(np.zeros((4, 2)), closed=True, fill=False,
                                           ec=LOG_COLOUR, lw=1.8, ls=(0, (3, 2)), zorder=4)),
             "trail": ax.plot([], [], color=c, lw=2.4, alpha=0.5, solid_capstyle="round",
                              zorder=4)[0],
             "ego": ax.add_patch(Polygon(np.zeros((4, 2)), closed=True, fc=c, ec="white", lw=1.0,
                                         zorder=6)),
             "cross": ax.plot([], [], marker="X", ms=20, color=c, mec="white", mew=1.8, ls="none",
                              zorder=8)[0]}
        ax.add_patch(Rectangle((0, 0.985), 1, 0.015, transform=ax.transAxes, color=c, zorder=10,
                               clip_on=False))
        ax.text(0.03, 0.95, _policy_label(name), transform=ax.transAxes, fontsize=17, fontweight="bold", color=c,
                va="top", zorder=10, bbox=dict(fc="white", ec="none", alpha=0.9, pad=3))
        P["clock"] = ax.text(0.97, 0.95, "", transform=ax.transAxes, fontsize=16, color=INK,
                             va="top", ha="right", zorder=10,
                             bbox=dict(fc="white", ec="none", alpha=0.9, pad=3))
        # the speed readout: without it "what is this car doing?" is guesswork
        P["speed"] = ax.text(0.97, 0.83, "", transform=ax.transAxes, fontsize=15, color=c,
                             va="top", ha="right", zorder=10, fontweight="bold",
                             bbox=dict(fc="white", ec="none", alpha=0.9, pad=3))
        P["status"] = ax.text(0.03, 0.83, "", transform=ax.transAxes, fontsize=15, color=INK,
                              va="top", zorder=10,
                              bbox=dict(fc="white", ec="none", alpha=0.9, pad=3))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_aspect("equal")
        panels.append(P)

    imgs = []
    for t in frames_t:
        for P in panels:
            R = rolls[P["name"]]
            over = R["at_fault"] or R["offroad"]
            tk = min(t, R["n"])
            te = tk if over else min(t, p.T - 1)
            for j, patch in enumerate(P["agents"]):
                if av[j, te]:
                    patch.set_xy(_corners(ag[j, te, 0], ag[j, te, 1], ag[j, te, 2],
                                          sz[j, 0], sz[j, 1]))
                    patch.set_visible(True)
                else:
                    patch.set_visible(False)
            e = p.ego_kin[te]
            P["ghost"].set_xy(_corners(e[0], e[1], e[2], L, Wd))
            tr = R["traj"]
            P["ego"].set_xy(_corners(tr[tk, 0], tr[tk, 1], tr[tk, 2], L, Wd))
            P["trail"].set_data(tr[max(0, tk - 40):tk + 1, 0], tr[max(0, tk - 40):tk + 1, 1])
            if over and t >= R["n"]:
                P["cross"].set_data([tr[R["n"], 0]], [tr[R["n"], 1]])
                what = "책임 충돌" if R["at_fault"] else "도로 이탈"
                P["status"].set_text(f"{R['n'] * dt:.1f}초에 {what}")
            else:
                P["cross"].set_data([], [])
                P["status"].set_text("")
            cx = tr[tk, 0] + ahead * math.cos(tr[tk, 2])
            cy = tr[tk, 1] + ahead * math.sin(tr[tk, 2])
            P["ax"].set_xlim(cx - half_w, cx + half_w)
            P["ax"].set_ylim(cy - half_h, cy + half_h)
            P["clock"].set_text(f"시간 {te * dt:4.1f}초")
            v = float(tr[tk, 3])
            P["speed"].set_text("정지" if v < 0.2 else f"{v:4.1f} m/s")
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)

    ext_out = os.path.splitext(out_path)[1].lower()
    if ext_out == ".gif":
        sample = Image.new("RGB", (W_PX, H_PX * 3))
        for k, im in enumerate((imgs[0], imgs[len(imgs) // 2], imgs[-1])):
            sample.paste(im, (0, H_PX * k))
        pal = sample.quantize(colors=96, method=Image.Quantize.MEDIANCUT)
        q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
        q[0].save(out_path, save_all=True, append_images=q[1:], duration=int(1000 / fps),
                  loop=0, optimize=True, disposal=1)
    else:
        if shutil.which("ffmpeg") is None:
            raise SystemExit(f"{ext_out} 저장에는 ffmpeg가 필요합니다. "
                             f"추가 도구 없이 저장하려면 --out <이름>.gif를 사용하세요.")
        # raw frames straight down ffmpeg's stdin: no extra Python dependency
        import subprocess
        pad_w, pad_h = W_PX + W_PX % 2, H_PX + H_PX % 2      # yuv420p needs even dimensions
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W_PX}x{H_PX}", "-r", str(fps), "-i", "-", "-an",
             "-vf", f"pad={pad_w}:{pad_h}", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
             "-crf", "20", out_path], stdin=subprocess.PIPE)
        for im in imgs:
            proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit(f"ffmpeg로 파일을 저장하지 못했습니다: {out_path}")
    if verbose:
        print(f"  저장: {out_path}  ({len(imgs)}프레임, {W_PX}x{H_PX}, "
              f"{os.path.getsize(out_path) / 1e6:.2f} MB)")
    return {"frames": len(imgs), "t_start": round(t0 * dt, 1), "t_end": round(t1 * dt, 1),
            "size": [W_PX, H_PX], "bytes": os.path.getsize(out_path)}
