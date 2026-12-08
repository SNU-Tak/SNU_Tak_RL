"""Top-view video of a CARLA eval episode from its recorder dump (dump_recordings.py), on the campus BEV map (12-07).
Every vehicle / walker as the recorder logged it; the ego (role ego_vehicle) red, parked cars grey, buses long.
One or more episodes side by side (e.g. before / after), each panel following its own ego, north-up window.

  python render_recording.py OUT.mp4 "title A|dumpA.txt|OUTCOME A" ["title B|dumpB.txt|OUTCOME B"] [--half 35] [--fps 10]
"""
import argparse
import os
import re
import shutil
import subprocess
import tempfile

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402

H5 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "carla_garage", "birds_eye_view",
                  "maps_2ppm_cv", "snu_eng_upper.h5")
EGO = (3.63, 1.90)
CAR = (4.6, 1.9)
BUS = (11.0, 2.6)

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("panels", nargs="+", help="title|dump.txt|outcome")
ap.add_argument("--half", type=float, default=35.0)
ap.add_argument("--fps", type=int, default=10)
A = ap.parse_args()


def parse(path):
    actors, frames, cur, creating = {}, [], None, None
    for ln in open(path):
        if ln.startswith("Frame "):
            m = re.match(r"Frame \d+ at ([\d.]+) seconds", ln)
            cur = {"t": float(m.group(1)), "pos": {}}
            frames.append(cur)
            creating = None
            continue
        s = ln.strip()
        m = re.match(r"Create (\d+): (\S+) \(\d+\)", s)
        if m:
            creating = int(m.group(1))
            actors[creating] = {"type": m.group(2), "role": ""}
            continue
        if creating is not None and s.startswith("role_name = "):
            actors[creating]["role"] = s.split("=", 1)[1].strip()
            continue
        m = re.match(r"Id: (\d+) Location: \(([-\d.e]+), ([-\d.e]+), [-\d.e]+\) Rotation: \([-\d.e]+, [-\d.e]+, ([-\d.e]+)\)", s)
        if m and cur is not None:
            cur["pos"][int(m.group(1))] = (float(m.group(2)) / 100, float(m.group(3)) / 100, np.radians(float(m.group(4))))
    ego = next(i for i, a in actors.items() if a["role"] == "ego_vehicle")
    frames = [f for f in frames if ego in f["pos"]]
    return actors, frames, ego


def box(x, y, yaw, size):
    L, W = size
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]])
    return np.c_[x + pts[:, 0] * c - pts[:, 1] * s, y + pts[:, 0] * s + pts[:, 1] * c]


f = h5py.File(H5, "r")
ppm, (ox, oy) = float(f.attrs["pixels_per_meter"]), f.attrs["world_offset_in_meters"]
road = f["road"][:] > 0
shoulder = (f["shoulder"][:] > 0) | (f["parking"][:] > 0)
side = f["sidewalk"][:] > 0
mark_y = (f["lane_marking_yellow_solid"][:] > 0) | (f["lane_marking_yellow_broken"][:] > 0)
mark_w = (f["lane_marking_white_solid"][:] > 0) | (f["lane_marking_white_broken"][:] > 0)
img = np.ones(road.shape + (3,)) * 0.97
img[side] = (0.90, 0.85, 0.74)
img[shoulder] = (0.80, 0.80, 0.80)
img[road] = (0.62, 0.62, 0.62)
img[mark_w] = (1.0, 1.0, 1.0)
img[mark_y] = (0.98, 0.80, 0.15)
H, W = road.shape

eps = []
for p in A.panels:
    title, path, outcome = (p.split("|") + ["", ""])[:3]
    eps.append((title, outcome) + parse(path))
n = max(len(e[3]) for e in eps)
tmp = tempfile.mkdtemp()
fig, axes = plt.subplots(1, len(eps), figsize=(6.4 * len(eps), 6.6), squeeze=False)
for k in range(n + 2 * A.fps):                         # hold the last frame (with the outcome) for 2 s
    for ax, (title, outcome, actors, frames, ego) in zip(axes[0], eps):
        ax.clear()
        fr = frames[min(k, len(frames) - 1)]
        ex, ey, eyaw = fr["pos"][ego]
        i0, i1 = int((ex - A.half - 5 - ox) * ppm), int((ex + A.half + 5 - ox) * ppm)
        j0, j1 = int((ey - A.half - 5 - oy) * ppm), int((ey + A.half + 5 - oy) * ppm)
        i0, j0 = max(i0, 0), max(j0, 0)
        ax.imshow(img[j0:j1, i0:i1], extent=[ox + i0 / ppm, ox + i1 / ppm, oy + j1 / ppm, oy + j0 / ppm],
                  interpolation="nearest")
        ax.set_xlim(ex - A.half, ex + A.half)
        ax.set_ylim(ey + A.half, ey - A.half)
        trail = np.array([g["pos"][ego][:2] for g in frames[:min(k, len(frames) - 1) + 1]])
        ax.plot(trail[:, 0], trail[:, 1], color=(0.85, 0.15, 0.1), lw=1.5, alpha=0.6)
        for i, (x, y, yaw) in fr["pos"].items():
            a = actors.get(i)
            if a is None or abs(x - ex) > A.half + 12 or abs(y - ey) > A.half + 12:
                continue
            t = a["type"]
            if i == ego:
                ax.add_patch(Polygon(box(x, y, yaw, EGO), closed=True, fc=(0.85, 0.1, 0.1), ec="k", lw=1.0, zorder=5))
            elif t.startswith("walker"):
                ax.add_patch(Circle((x, y), 0.45, fc=(0.1, 0.45, 0.9), ec="k", lw=0.8, zorder=4))
            elif t.startswith("vehicle"):
                size = BUS if ("bus" in t or "fusorosa" in t or "carlacola" in t) else CAR
                parked = a["role"].startswith("eval_parked")
                ax.add_patch(Polygon(box(x, y, yaw, size), closed=True, fc=(0.55, 0.55, 0.6) if parked else (0.2, 0.3, 0.55),
                                     ec="k", lw=0.6, zorder=3))
        if len(frames) > 1:
            j = min(k, len(frames) - 1)
            p0 = frames[max(j - 2, 0)]["pos"][ego]
            dt = fr["t"] - frames[max(j - 2, 0)]["t"]
            v = np.hypot(ex - p0[0], ey - p0[1]) / dt if dt > 0 else 0.0
        else:
            v = 0.0
        end = " — " + outcome if (outcome and k >= len(frames) - 1) else ""
        ax.set_title(f"{title}\nt = {fr['t']:5.1f} s   v = {v * 3.6:4.1f} km/h{end}", fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(tmp, f"{k:05d}.png"), dpi=80)
plt.close(fig)
enc = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(A.fps), "-i", os.path.join(tmp, "%05d.png"),
       "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", os.path.abspath(A.out)]
if not shutil.which("ffmpeg"):                         # no host ffmpeg: the eval image's (/home and /tmp mounted)
    enc = ["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{os.path.expanduser('~')}:{os.path.expanduser('~')}", "-v", "/tmp:/tmp",
           "snu-taxi-eval:humble"] + enc
subprocess.run(enc, check=True)
shutil.rmtree(tmp)
print(f"wrote {A.out}: {n} frames")
