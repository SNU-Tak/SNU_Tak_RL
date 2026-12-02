#!/usr/bin/env python3
"""RL-only scenes made from existing CARLA windows (ours): the cases the CARLA campus test failed, and the team's
test scenarios (2026-12-01: oncoming car over the centre line, lead car stopping / crawling, bus at a stop with parked
cars and early departure, cars / walkers popping out at junctions, walker stopping on the road, jaywalking).

    python minisim/scripts/make_hard_scenes.py --data ../datasets/sim_v8 --out ../datasets/sim_v9h --workers 4

--out gets a symlink to every --data window plus new windows:
  bus    SNU windows: a stopped bus (11 x 2.6 m) at a stop 15-35 m ahead (the expert drives >= 8 m past it) on a straight,
         sticking into the ego's lane by p in {0, 0.5, 1, 1.5, 2} m on the curb side (the side with the nearer road
         edge; the other side must have room to pass), with 0-3 parked cars along the curb before / after it. With
         p BUS_GO_P the bus pulls out (1.2 m/s^2, into the lane centre over 4 s) 2 s before .. 1 s after the expert is
         15 m behind it: token "+busgo".
  onc    SNU two-way windows: an oncoming car (5-10 m/s) meeting the expert, its body p in {0, 0.5, 1, 1.5} m over the
         centre line the whole way (1.5: the ego has to keep right within its lane).
  walk   SNU windows: a walker crossing the expert's path at 1.0-2.5 m/s, reaching it dt in [-1.5, 1.5] s from the
         expert, appearing only 3-7 m from the path (from behind something); with p WALK_STOP_P it stops 5 s on the
         road within 1 m of the path ("+walkstop", a walker freezing on the crosswalk).
  cross  any window: one logged vehicle whose path crosses the expert's (> 45 deg, < 1.5 m apart) is time-shifted so it
         reaches the crossing point dt in [-1.5, 1.5] s from the expert (it does not yield in log replay).
  xcar   SNU windows: where a side road meets the expert's path (drivable 3-12 m off it; SNU junctions are mostly T),
         a car pulls out of it across the path at right angles (4-8 m/s, appearing 8-20 m off the path), reaching
         the path dt in [-1.5, 1.5] s from the expert, gone 3 m past it.
  mix    SNU windows: an xcar + a walker crossing within +-1 s of it (cars and walkers at one junction).
The lead car stopping hard / for good / crawling at 5 km/h is plantsim's front-vehicle braking (BRAKE_STAY,
BRAKE_CRAWL), not a scene here. The minisim has no crosswalk layer: a crosswalk crossing and jaywalking are the same
walk scene. A car closing in from behind is left out (the ego cannot avoid it; IDM followers brake for the ego).
The ego log is unchanged, so the expert itself would collide: these windows are for RL (and their own evaluation)
only. Token = original token + "+bus..." etc., so plantsim.route_split keeps them with their route.
road_key stays the original's (one raster in memory for both).

Wired in from sim_v8 (2026-11-30): train_bc skips tokens with "+"; PlantEnv keeps "+cross" / "+onc" / "+busgo"
/ "+xcar" windows log replay (those agents must not yield, IDM would; "+mix" tokens start with "+xcar").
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
CAR = (4.6, 1.9)
LANE_HALF = 1.75
LANE_W = 3.5                         # lane centre to the oncoming lane's centre (SNU: one lane each way)
INTRUDE = (0.0, 0.5, 1.0, 1.5, 2.0)  # m into the ego's lane
PASS_ROOM = 3.0                      # drivable width needed beyond the ego's lane on the other side [m]
BUS_GO_P, BUS_GO_ACC, BUS_GO_MERGE = 0.4, 1.2, 4.0
PARK_GAP = 1.5                       # m between parked cars / the bus
ONC_P, ONC_INTRUDE, ONC_SPEED = 0.5, (0.0, 0.5, 1.0, 1.5), (5.0, 10.0)
# Physically avoidable scenes only (user 2026-12-02): an oncoming car leaves the ego >= EGO_W + 2 PASS_MARGIN beside it;
# a crossing car / walker either misses the expert's path or shows up early enough to stop for it (REACT_S, BRAKE_A).
EGO_L, EGO_W, PASS_MARGIN, REACT_S, BRAKE_A = 3.63, 1.90, 0.2, 0.3, 7.0
REJECT = {}


def avoidable(E, A, V, half):
    """Crossing agent A (T x 5, valid V, half size) vs the expert E: the expert's own path clears it, or the ego can
    stop before the conflict point from when A appears."""
    ts = np.nonzero(V)[0]
    if not len(ts):
        return True
    D = np.linalg.norm(E[:, None, :2] - A[None, ts, :2], axis=-1)        # expert step x agent step
    same = D[ts, np.arange(len(ts))]
    if same.min() > EGO_L / 2 + half + 0.3:
        return True                                                        # the expert passes clear of it
    te = int(np.unravel_index(D.argmin(), D.shape)[0])                     # expert step at the conflict point
    ta = int(ts[0])
    if te <= ta:
        return False                                                       # appears when the ego is already there
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(E[:, :2], axis=0), axis=1))]
    v = float(E[ta, 3])
    return s[te] - s[ta] - (EGO_L / 2 + half + 0.5) >= v * REACT_S + v * v / (2 * BRAKE_A)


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


def add_agent(d, tr, valid, size, typ):
    """d + one agent (tr (T, 5): x, y, yaw, vx, vy); logged agents that come within its box (grown by their own half
    size) on a step where both are valid are dropped."""
    ag, va, sz = d["agents"], d["agents_valid"], d["agents_size"]
    c, s_ = np.cos(tr[:, 2]), np.sin(tr[:, 2])
    dx, dy = ag[..., 0] - tr[None, :, 0], ag[..., 1] - tr[None, :, 1]
    lx, ly = dx * c + dy * s_, -dx * s_ + dy * c
    hit = (va & valid[None] & (np.abs(lx) < size[0] / 2 + sz[:, None, 0] / 2)
           & (np.abs(ly) < size[1] / 2 + sz[:, None, 1] / 2)).any(1)
    new = (tr * valid[:, None]).astype(np.float32)
    d = dict(d)
    d["agents"] = np.concatenate([new[None], ag[~hit]])
    d["agents_valid"] = np.concatenate([valid[None], va[~hit]])
    d["agents_size"] = np.concatenate([np.array([size], np.float32), sz[~hit]])
    d["agents_type"] = np.concatenate([np.full(1, typ, d["agents_type"].dtype), d["agents_type"][~hit]])
    return d


def route_frame(d):
    r = resample_polyline(d["route"].astype(np.float64), ROUTE_DS)
    ryaw, rcurv = polyline_frame(r, ROUTE_DS)
    nrm = np.stack([-np.sin(ryaw), np.cos(ryaw)], 1)
    se = project_numpy(r, d["ego"][:, 0], d["ego"][:, 1])[0]       # the expert's arclength per step
    return r, ryaw, rcurv, nrm, se


def bus_scene(d, rng, dt=0.1):
    r, ryaw, rcurv, nrm, se = route_frame(d)
    T = d["ego"].shape[0]
    sb = se[0] + rng.uniform(15.0, 35.0)
    i = int(sb / ROUTE_DS)
    if se[-1] < sb + 8.0 or i + 30 >= len(r) or i < 20 or np.abs(rcurv[i - 20:i + 20]).max() > 0.03:
        return None
    n = nrm[i]
    e_pos, e_neg = edge_dist(d, r[i], n), edge_dist(d, r[i], -n)
    sgn, other = (1.0, e_neg) if e_pos < e_neg else (-1.0, e_pos)          # curb side = sgn * nrm
    if other < LANE_HALF + PASS_ROOM:
        return None
    p = float(rng.choice(INTRUDE))
    off0 = LANE_HALF - p + BUS[1] / 2
    tr = np.zeros((T, 5))
    tr[:, :2], tr[:, 2] = r[i] + sgn * n * off0, ryaw[i]
    go = rng.random() < BUS_GO_P
    if go:
        te = int(np.argmax(se >= sb - BUS[0] / 2 - 15.0))
        tgo = max(5, te + int(round(rng.uniform(-2.0, 1.0) / dt)))
        tau = np.clip((np.arange(T) - tgo) * dt, 0.0, None)
        v = np.minimum(BUS_GO_ACC * tau, 8.0)
        s = sb + np.cumsum(v) * dt
        k = np.clip(np.round(s / ROUTE_DS).astype(int), 0, len(r) - 1)
        off = off0 * np.clip(1.0 - tau / BUS_GO_MERGE, 0.0, 1.0)
        tr[:, :2] = r[k] + sgn * nrm[k] * off[:, None]
        tr[:, 2] = ryaw[k]
        tr[:, 3], tr[:, 4] = v * np.cos(ryaw[k]), v * np.sin(ryaw[k])
        valid = s < (len(r) - 1) * ROUTE_DS
    else:
        valid = np.ones(T, bool)
    d = add_agent(d, tr, valid, BUS, 0)
    n_park = int(rng.integers(0, 4))
    ends = {-1: sb - BUS[0] / 2, 1: sb + BUS[0] / 2}                       # next free spot behind / ahead of the bus
    placed = 0
    for _ in range(n_park):
        side = int(rng.choice([-1, 1]))
        sc = ends[side] + side * (PARK_GAP + CAR[0] / 2)
        ends[side] = sc + side * CAR[0] / 2
        j = int(sc / ROUTE_DS)
        if j < 10 or j + 10 >= len(r) or np.abs(rcurv[j - 10:j + 10]).max() > 0.03:
            continue
        pc = rng.choice([0.0, 0.3])                                        # parked on the line / a little in the lane
        car = np.zeros((T, 5))
        car[:, :2], car[:, 2] = r[j] + sgn * nrm[j] * (LANE_HALF - pc + CAR[1] / 2), ryaw[j]
        d = add_agent(d, car, np.ones(T, bool), CAR, 0)
        placed += 1
    return d, f"+bus{'go' if go else ''}{p:.1f}n{placed}"


def onc_scene(d, rng, dt=0.1):
    """An oncoming car on the other lane of a two-way road meeting the expert, its body p m over the centre line."""
    r, ryaw, rcurv, nrm, se = route_frame(d)
    E = d["ego"]
    T = E.shape[0]
    cand = np.nonzero(E[20:T - 20, 3] > 2.0)[0] + 20
    if not len(cand):
        return None
    te = int(rng.choice(cand))
    i0 = int(np.clip(se[te] / ROUTE_DS, 0, len(r) - 1))
    e_pos, e_neg = edge_dist(d, r[i0], nrm[i0]), edge_dist(d, r[i0], -nrm[i0])
    sgn = -1.0 if e_pos < e_neg else 1.0                                   # away from the curb
    near = np.arange(max(0, i0 - 60), min(len(r), i0 + 60))               # +-30 m: an oncoming lane all along
    lp = r[near] + sgn * nrm[near] * LANE_W
    if drivable(d, lp[:, 0], lp[:, 1]).mean() < 0.9:
        return None
    u, p = rng.uniform(*ONC_SPEED), float(rng.choice(ONC_INTRUDE))
    s = se[te] + u * dt * (te - np.arange(T))
    k = np.round(s / ROUTE_DS).astype(int)
    valid = (k >= 0) & (k < len(r))
    k = k.clip(0, len(r) - 1)
    tr = np.zeros((T, 5))
    tr[:, :2] = r[k] + sgn * nrm[k] * (LANE_HALF + CAR[1] / 2 - p)
    tr[:, 2] = wrap_angle(ryaw[k] + np.pi)
    tr[:, 3], tr[:, 4] = u * np.cos(tr[:, 2]), u * np.sin(tr[:, 2])
    if valid.sum() < 20 or valid[0] and np.hypot(*(tr[0, :2] - E[0, :2])) < 8.0:
        return None
    meet = np.arange(max(0, i0 - 20), min(len(r), i0 + 20))                # +-10 m around the meeting point
    inner = r[meet] + sgn * nrm[meet] * (LANE_HALF - p)                    # the car's edge on the ego's side
    if min(edge_dist(d, q, -sgn * n_) for q, n_ in zip(inner, nrm[meet])) < EGO_W + 2 * PASS_MARGIN:
        REJECT["onc"] = REJECT.get("onc", 0) + 1
        return None
    return add_agent(d, tr, valid, CAR, 0), f"+onc{p:.1f}"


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
        if not avoidable(E, new, nv, float(np.hypot(*d["agents_size"][j])) / 2):
            REJECT["cross"] = REJECT.get("cross", 0) + 1
            continue
        d = dict(d)
        d["agents"], d["agents_valid"] = ag.copy(), va.copy()
        d["agents"][j], d["agents_valid"][j] = new, nv
        return d, f"+cross{off:+.1f}"
    return None


XCAR_SPEED, XCAR_APPEAR, XCAR_P = (4.0, 8.0), (8.0, 20.0), 0.5


def junction_steps(d, E, lo=20, hi=20, reach=12.0):
    """(step, side) of moving expert steps with a side road: drivable 3..reach m off the path on that side."""
    T = E.shape[0]
    out = []
    q = np.arange(3.0, reach, 0.5)
    for t in range(lo, T - hi, 5):
        if E[t, 3] <= 2.0:
            continue
        n = np.array([-np.sin(E[t, 2]), np.cos(E[t, 2])])
        for side in (-1.0, 1.0):
            if drivable(d, E[t, 0] + side * q * n[0], E[t, 1] + side * q * n[1]).mean() >= 0.95:
                out.append((t, side))
    return out


def xcar_scene(d, rng, dt=0.1):
    """A car pulling out of a side road across the expert's path at right angles (4-8 m/s, appearing 8-20 m off the
    path), reaching the path off in [-1.5, 1.5] s from the expert; gone 3 m past it (it turned). Log replay, no
    yielding. Returns (d, tag, step)."""
    E = d["ego"]
    T = E.shape[0]
    cand = junction_steps(d, E)
    if not cand:
        return None
    te, side = cand[int(rng.integers(len(cand)))]
    u, off = rng.uniform(*XCAR_SPEED), rng.uniform(-1.5, 1.5)
    q = (te + off / dt - np.arange(T)) * dt * u
    valid = (q <= rng.uniform(*XCAR_APPEAR)) & (q >= -3.0)
    n = np.array([-np.sin(E[te, 2]), np.cos(E[te, 2])])
    head = -side * n
    tr = np.zeros((T, 5))
    tr[:, :2] = E[te, :2] + (side * q)[:, None] * n
    tr[:, 2], tr[:, 3], tr[:, 4] = np.arctan2(head[1], head[0]), u * head[0], u * head[1]
    if valid.sum() < 15 or valid[0] and np.hypot(*(tr[0, :2] - E[0, :2])) < 8.0:
        return None
    if not avoidable(E, tr, valid, float(np.hypot(*CAR)) / 2):
        REJECT["xcar"] = REJECT.get("xcar", 0) + 1
        return None
    return add_agent(d, tr, valid, CAR, 0), f"+xcar{off:+.1f}", te


WALKER = 0.64                        # m, the larger of the two CARLA walker boxes in snu_v3
WALK_SPEED = (1.0, 2.5)              # m/s: the CARLA walkers that hit v6 crossed at 1.3 / 1.7 m/s (11-27); + runners
WALK_LAT = 7.0                       # m off the expert's path where the walker disappears
WALK_APPEAR = (3.0, 7.0)             # m off the path where it appears (popping out from behind something)
WALK_STOP_P, WALK_STOP_S, WALK_STOP_LAT = 0.3, 5.0, 1.0


def walk_scene(d, rng, dt=0.1, te=None):
    """A walker crossing the expert's path at right angles at WALK_SPEED, reaching it off in [-1.5, 1.5] s from the
    expert (the replayed walker does not yield); with p WALK_STOP_P it stands still WALK_STOP_S s on the road."""
    E = d["ego"]
    T = E.shape[0]
    if te is None:
        cand = np.nonzero(E[20:T - 20, 3] > 2.0)[0] + 20
        if not len(cand):
            return None
        te = int(rng.choice(cand))
    u, off, side = rng.uniform(*WALK_SPEED), rng.uniform(-1.5, 1.5), rng.choice([-1.0, 1.0])
    app = rng.uniform(*WALK_APPEAR)
    tc = te + off / dt
    t = np.arange(T, dtype=np.float64)
    stop = rng.random() < WALK_STOP_P
    paused = np.zeros(T, bool)
    if stop:                                                               # stands at q_stop for WALK_STOP_S
        tp = tc - rng.uniform(-WALK_STOP_LAT, WALK_STOP_LAT) / u / dt
        paused = (t >= tp) & (t < tp + WALK_STOP_S / dt)
        t = np.where(t < tp, t, np.maximum(tp, t - WALK_STOP_S / dt))
    q = (tc - t) * dt * u                                                  # distance to go to the path
    ok = (q <= app) & (q >= -WALK_LAT)
    n = np.array([-np.sin(E[te, 2]), np.cos(E[te, 2])])
    pos = E[te, :2] + (side * q)[:, None] * n
    if ok[0] and np.hypot(*(pos[0] - E[0, :2])) < 8.0 or ok.sum() < 20:
        return None
    if not avoidable(E, np.c_[pos, np.zeros((T, 3))], ok, WALKER / 2):
        REJECT["walk"] = REJECT.get("walk", 0) + 1
        return None
    w = np.zeros((1, T, 5), np.float32)
    head = -side * n
    w[0, :, :2], w[0, :, 2] = pos, np.arctan2(head[1], head[0])
    w[0, :, 3:5] = (u * ~paused)[:, None] * head
    w[0, ~ok] = 0.0
    d = dict(d)
    d["agents"] = np.concatenate([d["agents"], w])
    d["agents_valid"] = np.concatenate([d["agents_valid"], ok[None]])
    d["agents_size"] = np.concatenate([d["agents_size"], np.full((1, 2), WALKER, np.float32)])
    d["agents_type"] = np.concatenate([d["agents_type"], np.ones(1, d["agents_type"].dtype)])
    return d, f"+walk{'stop' if stop else ''}{off:+.1f}"


def work(args):
    path, out, seed = args
    rng = np.random.default_rng(seed)
    d = load_scenario(path)
    tok = d["meta"]["token"]
    snu = "snu_eng_upper" in tok.split("__")[1]
    made = []
    REJECT.clear()

    def keep(res, kind, base=tok):
        if res:
            save(res[0], base + res[1], out, kind)
            made.append(kind)
        return res

    if snu:
        keep(bus_scene(d, rng), "bus")
        if rng.random() < WALK_P:
            keep(walk_scene(d, rng), "walk")
        if rng.random() < ONC_P:
            keep(onc_scene(d, rng), "onc")
        if rng.random() < XCAR_P:
            x = xcar_scene(d, rng)
            keep(x and x[:2], "xcar")
    if rng.random() < CROSS_P:
        keep(cross_scene(d, rng), "cross")
    if snu and rng.random() < MIX_P:                       # car + walker at one junction, the walker +-1 s
        x = xcar_scene(d, rng)
        if x:
            w = walk_scene(x[0], rng, te=int(np.clip(x[2] + rng.integers(-10, 11), 20, d["ego"].shape[0] - 21)))
            if w:
                keep(w, "mix", tok + x[1])
    return made + [f"rejected_{k}" for k, v in REJECT.items() for _ in range(v)]   # not avoidable (counted by main)


CROSS_P = 0.25
WALK_P = 0.5                         # fraction of SNU windows tried for a crossing walker
MIX_P = 0.5                          # fraction of SNU windows tried for a junction car + walker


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
    counts = {k: 0 for k in ("bus", "onc", "walk", "xcar", "cross", "mix")}
    with ProcessPoolExecutor(A.workers, initializer=_set_p, initargs=(A.cross_p,)) as ex:
        for n, made in enumerate(ex.map(work, jobs, chunksize=64)):
            for k in made:
                counts[k] = counts.get(k, 0) + 1
            if (n + 1) % 2000 == 0:
                print(f"  {n + 1}/{len(jobs)} {counts}", flush=True)
    print(f"{len(files)} windows linked, new: {counts}")


def _set_p(p):
    global CROSS_P
    CROSS_P = p


if __name__ == "__main__":
    main()
