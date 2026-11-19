#!/usr/bin/env python3
"""RL-only scenes made from existing CARLA windows (ours): the cases the CARLA campus test failed.

    python minisim/scripts/make_hard_scenes.py --data ../datasets/sim_v4 --out ../datasets/sim_v5 --workers 4

--out gets a symlink to every --data window plus new windows:
  bus    SNU windows: a stopped bus (11 x 2.6 m) at a stop 15-35 m ahead (the expert drives >= 8 m past it) on a straight, sticking into the ego's lane by
         p in {0, 0.5, 1, 1.5, 2} m on the curb side (the side with the nearer road edge; the other side must have
         room to pass). Logged agents that would drive through it are dropped; oncoming traffic stays.
  cross  any window: one logged vehicle whose path crosses the expert's (> 45 deg, < 1.5 m apart) is time-shifted so it
         reaches the crossing point dt in [-1.5, 1.5] s from the expert (it does not yield in log replay).
The ego log is unchanged, so the expert itself would collide: these windows are for RL (and their own evaluation)
only. Token = original token + "+bus<p>" / "+cross<dt>", so plantsim.route_split keeps them with their route.
road_key stays the original's (one raster in memory for both).

ON HOLD (2026-11-19): the teammate builds SNU-map scenarios. Not wired in: train_bc / train_rl would treat these as
normal windows (BC must skip tokens with "+"). Yield on a sample: bus ~16 % of SNU windows (the expert rarely drives
far enough in 15 s), cross ~2 % of all windows.
"""
import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from minisim.geometry import polyline_frame, resample_polyline, wrap_angle  # noqa: E402
from minisim.scenario import ROUTE_DS, load_scenario, project_numpy, save_scenario  # noqa: E402

BUS = (11.0, 2.6)                    # length, width [m]
LANE_HALF = 1.75
INTRUDE = (0.0, 0.5, 1.0, 1.5, 2.0)  # m into the ego's lane
PASS_ROOM = 3.0                      # drivable width needed beyond the ego's lane on the other side [m]


def drivable(d, px, py):
    r, (ox, oy), res = d["drivable"], d["raster_origin"], float(d["raster_res"])
    ix, iy = np.floor((px - ox) / res).astype(int), np.floor((py - oy) / res).astype(int)
    ok = (ix >= 0) & (ix < r.shape[1]) & (iy >= 0) & (iy < r.shape[0])
    return ok & ((r[iy.clip(0, r.shape[0] - 1), ix.clip(0, r.shape[1] - 1)] & 3) >= 1)


def edge_dist(d, p, n, far=12.0):
    """Distance from p along the unit vector n to the first non-drivable point [m] (far if none)."""
    t = np.arange(0.0, far, 0.25)
    off = ~drivable(d, p[0] + t * n[0], p[1] + t * n[1])
    return float(t[off.argmax()]) if off.any() else far


def save(d, token, out, kind):
    meta = dict(d["meta"], token=token, scenario_type=f"carla_{kind}")
    extra = {k: d[k] for k in ("expert_path",) if k in d}
    save_scenario(os.path.join(out, token + ".npz"), meta, d["ego"], d["ego_size"], d["route"], d["agents"],
                  d["agents_valid"], d["agents_size"], d["agents_type"], d["lanes"], d["lanes_len"], d["drivable"],
                  d["raster_origin"], d["raster_res"], **extra)


def bus_scene(d, rng):
    r = resample_polyline(d["route"].astype(np.float64), ROUTE_DS)
    ryaw, rcurv = polyline_frame(r, ROUTE_DS)
    s0 = project_numpy(r, d["ego"][:1, 0], d["ego"][:1, 1])[0][0]
    s_end = project_numpy(r, d["ego"][-1:, 0], d["ego"][-1:, 1])[0][0]
    sb = s0 + rng.uniform(15.0, 35.0)
    i = int(sb / ROUTE_DS)
    if s_end < sb + 8.0 or i + 30 >= len(r) or i < 20 or np.abs(rcurv[i - 20:i + 20]).max() > 0.03:
        return None
    n = np.array([-np.sin(ryaw[i]), np.cos(ryaw[i])])
    e_pos, e_neg = edge_dist(d, r[i], n), edge_dist(d, r[i], -n)
    curb, other = (n, e_neg) if e_pos < e_neg else (-n, e_pos)
    if other < LANE_HALF + PASS_ROOM:
        return None
    p = float(rng.choice(INTRUDE))
    c = r[i] + curb * (LANE_HALF - p + BUS[1] / 2)
    # drop logged agents whose centre ever comes within the bus box grown by their own half size
    ag, va, sz = d["agents"], d["agents_valid"], d["agents_size"]
    cb, sb_ = np.cos(ryaw[i]), np.sin(ryaw[i])
    dx, dy = ag[..., 0] - c[0], ag[..., 1] - c[1]
    lx, ly = dx * cb + dy * sb_, -dx * sb_ + dy * cb
    hit = (va & (np.abs(lx) < BUS[0] / 2 + sz[:, None, 0] / 2) & (np.abs(ly) < BUS[1] / 2 + sz[:, None, 1] / 2)).any(1)
    T = d["ego"].shape[0]
    bus = np.zeros((1, T, 5), np.float32)
    bus[0, :, 0], bus[0, :, 1], bus[0, :, 2] = c[0], c[1], ryaw[i]
    d = dict(d)
    d["agents"] = np.concatenate([bus, ag[~hit]])
    d["agents_valid"] = np.concatenate([np.ones((1, T), bool), va[~hit]])
    d["agents_size"] = np.concatenate([np.array([BUS], np.float32), sz[~hit]])
    d["agents_type"] = np.concatenate([np.zeros(1, d["agents_type"].dtype), d["agents_type"][~hit]])
    return d, f"+bus{p:.1f}"


def cross_scene(d, rng, dt=0.1):
    E = d["ego"]
    T = E.shape[0]
    moving = np.r_[np.linalg.norm(np.diff(E[:, :2], axis=0), axis=1) > 0.05, False]
    ag, va, ty = d["agents"], d["agents_valid"], d["agents_type"]
    for j in rng.permutation(len(ag)):
        if ty[j] != 0 or va[j].sum() < 20 or np.hypot(ag[j, va[j], 3], ag[j, va[j], 4]).mean() < 2.0:
            continue
        tj_all = np.nonzero(va[j])[0]
        te_all = np.nonzero(moving)[0]
        if len(te_all) < 10:
            return None
        D = np.linalg.norm(E[te_all, :2][:, None] - ag[j][tj_all, :2][None], axis=-1)
        a, b = np.unravel_index(D.argmin(), D.shape)
        te, tj = te_all[a], tj_all[b]
        ang = abs(wrap_angle(E[te, 2] - ag[j, tj, 2]))
        if D[a, b] > 1.5 or not (np.pi / 4 < ang < 5 * np.pi / 6) or not (15 <= te <= T - 20):
            continue
        off = rng.uniform(-1.5, 1.5)
        shift = te + int(round(off / dt)) - tj
        src = np.arange(T) - shift
        ok = (src >= 0) & (src < T)
        new = np.zeros_like(ag[j])
        nv = np.zeros(T, bool)
        new[ok], nv[ok] = ag[j, src[ok]], va[j, src[ok]]
        if nv[0] and np.hypot(*(new[0, :2] - E[0, :2])) < 8.0:
            continue
        d = dict(d)
        d["agents"], d["agents_valid"] = ag.copy(), va.copy()
        d["agents"][j], d["agents_valid"][j] = new, nv
        return d, f"+cross{off:+.1f}"
    return None


def work(args):
    path, out, seed = args
    rng = np.random.default_rng(seed)
    d = load_scenario(path)
    tok = d["meta"]["token"]
    made = []
    if "snu_eng_upper" in tok.split("__")[1]:
        res = bus_scene(d, rng)
        if res:
            save(res[0], tok + res[1], out, "bus")
            made.append("bus")
    if rng.random() < CROSS_P:
        res = cross_scene(d, rng)
        if res:
            save(res[0], tok + res[1], out, "cross")
            made.append("cross")
    return made


CROSS_P = 0.25


def main():
    global CROSS_P
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cross-p", type=float, default=0.25, help="fraction of windows tried for a crossing scene")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    A = ap.parse_args()
    CROSS_P = A.cross_p
    os.makedirs(A.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(A.data, "*.npz")))
    files = [f for f in files if "+" not in os.path.basename(f)]
    if A.limit:
        files = files[:A.limit]
    for f in files:                                   # the originals: symlinks
        dst = os.path.join(A.out, os.path.basename(f))
        if not os.path.lexists(dst):
            os.symlink(os.path.abspath(f), dst)
    jobs = [(f, A.out, A.seed * 1_000_003 + i) for i, f in enumerate(files)]
    counts = {"bus": 0, "cross": 0}
    with ProcessPoolExecutor(A.workers, initializer=_set_p, initargs=(A.cross_p,)) as ex:
        for n, made in enumerate(ex.map(work, jobs, chunksize=64)):
            for k in made:
                counts[k] += 1
            if (n + 1) % 2000 == 0:
                print(f"  {n + 1}/{len(jobs)} {counts}", flush=True)
    print(f"{len(files)} windows linked, new: {counts}")


def _set_p(p):
    global CROSS_P
    CROSS_P = p


if __name__ == "__main__":
    main()
