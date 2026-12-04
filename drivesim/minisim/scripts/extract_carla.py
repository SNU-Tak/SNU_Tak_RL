#!/usr/bin/env python3
"""Export PlanT / carla_garage data routes to minisim's format: 15 s windows at 10 Hz, one .npz each.

    python minisim/scripts/extract_carla.py --data ../datasets/walkers_v1/data --out /path/carla_sim \
        --workers 4 [--limit 20]

Source per route (4 Hz frames): boxes/<f>.json.gz (ego_car + every actor in ~130 m with id and world
matrix) and measurements/<f>.json.gz (ego speed). Map: carla_garage BEV h5 (0.5 m), cropped per window.

Frame: CARLA world coordinates shifted by the window's first ego position, NOT rotated, so the 0.5 m
map pixels are copied as they are (h5 and minisim are both indexed [y, x]). CARLA is
left-handed (y mirrored); the motion model x += d cos psi, y += d sin psi is the same on the mirrored
plane, only the sign of a "left" curvature flips -- consistent for logs, sim and policy alike.
4 Hz -> 10 Hz by cubic interpolation (linear corners would put curvature spikes into the expert
actions). Two paths per window: ``expert_path`` = the logged ego path from the window start until 60 m past the
window end, smoothed -- only used to rebuild the ego log; ``route`` = CARLA's planner route (measurements'
``route_original``: 20 points 1 m apart, 2.5-21.5 m ahead in the ego frame of ego_matrix), stitched over the frames
from the window start into one lane-centre polyline (it does NOT contain the expert's avoidance swerves; the policy,
progress, lateral offset and corridor use it). Both are extended straight where the data ends sooner (only the
50 m lookahead sees that part).
Traffic lights / stop signs are not exported yet (minisim has no signal state).

Always run validate_data.py on the result.
"""
import argparse
import glob
import gzip
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import numpy as np
import torch
from scipy.interpolate import CubicSpline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from minisim.config import ActionConfig   # noqa: E402
from minisim.geometry import obb_overlap, polyline_frame, resample_polyline   # noqa: E402
from minisim.scenario import ROUTE_DS, project_numpy, save_scenario   # noqa: E402

SRC_HZ, DT, T_STEPS = 4, 0.1, 151           # 15 s windows
WIN = round((T_STEPS - 1) * DT * SRC_HZ)    # 60 source frames per window
TYPE = {"car": 0, "walker": 1, "static_car": 0, "static": 3}   # parked cars = vehicles, as in PlanT
MAX_AGENTS = 32
MAX_DEV = 2.0                               # m, rebuilt ego vs the raw log (else the window is dropped)
ACT = ActionConfig()
A_RANGE = (-ACT.accel_scale, ACT.accel_scale)   # rebuilt ego accel limits; --accel-range -6,2.2 = deploy chain (plantsim.CHAIN)
KP, KD = 2.0, 2.0                           # progress tracking of the rebuilt ego (1/s^2, 1/s)
MAX_JUMP = 10.0                             # m per 0.25 s source frame (40 m/s)
ROUTE_AHEAD = 60.0                          # route must run this far past the window end (50 m lookahead)
STITCH_DIST = 3.0                           # m, a planner point joins the stitched route if this close to its end
STITCH_MIN = 0.5                            # m, ... and at least this far ahead along its tangent (dedup)
ROUTE_BACK = 10.0                           # m, route_original starts 2.5 m ahead: extend it back past the ego
CONTACT_SHRINK = 0.0                        # m off both boxes' length and width for the logged-contact drop (--contact-shrink)
MARGIN = 40.0                             # map crop around the ego path and route (rays reach 30 m)
H5 = os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 3,
                  "carla_garage", "birds_eye_view", "maps_2ppm_cv")


def _load(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def _yaw(m):
    return np.arctan2(m[1][0], m[0][0])


def _smooth(xy, win=9):
    if len(xy) < win:
        return xy
    k, pad = np.ones(win) / win, win // 2
    return np.stack([np.convolve(np.pad(xy[:, c], pad, mode="edge"), k, mode="valid") for c in (0, 1)], 1)


def _crop(town, x0, x1, y0, y1):
    """Drivable raster over the world box, minisim layout [y, x], 0 off / 1 shoulder+parking / 2 road in the low
    2 bits, + 4 where a solid lane marking (white or yellow) is painted (DriveRL's cross-lane term)."""
    with h5py.File(os.path.join(H5, f"{town}.h5"), "r") as f:
        ppm, (ox, oy) = float(f.attrs["pixels_per_meter"]), f.attrs["world_offset_in_meters"]
        n = f["road"].shape[0]                    # square
        i0, i1 = int(np.floor((x0 - ox) * ppm)), int(np.ceil((x1 - ox) * ppm))
        j0, j1 = int(np.floor((y0 - oy) * ppm)), int(np.ceil((y1 - oy) * ppm))
        i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, n), min(j1, n)
        road = f["road"][j0:j1, i0:i1] > 0          # h5 rows = y, columns = x (checked on logged ego paths)
        side = (f["shoulder"][j0:j1, i0:i1] > 0) | (f["parking"][j0:j1, i0:i1] > 0)
        solid = (f["lane_marking_white_solid"][j0:j1, i0:i1] > 0) | (f["lane_marking_yellow_solid"][j0:j1, i0:i1] > 0)
    r = (np.where(road, 2, np.where(side, 1, 0)) | (4 * solid)).astype(np.uint8)
    return r, (ox + i0 / ppm, oy + j0 / ppm), 1.0 / ppm


def _contact(egolog, ego_size, agents, valid, asize, shrink=0.0):
    """Does the logged ego overlap an agent anywhere in the window? (CARLA logs hold a few cars wedged
    into a stopped ego, and the smoothed ego can graze a lead car; RL must not start inside a collision)."""
    e = torch.as_tensor(egolog, dtype=torch.float32)[None]
    a, sz = torch.as_tensor(agents), torch.as_tensor(asize)[:, None, :].expand(-1, T_STEPS, -1) - shrink
    L, W = (torch.full((1, 1), float(x) - shrink) for x in ego_size)
    ov = obb_overlap(e[..., 0], e[..., 1], e[..., 2], L, W, a[..., 0], a[..., 1], a[..., 2], sz[..., 0], sz[..., 1])
    return bool((ov & torch.as_tensor(valid)).any())


def _extend(path, length):
    """Append ``length`` m (1 m steps) straight along the heading of the last 5 m."""
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    k = np.searchsorted(seg, seg[-1] - 5.0)
    hd = path[-1] - path[min(k, len(path) - 2)]
    if np.linalg.norm(hd) < 1.0:
        return None
    extra = np.arange(1, int(length) + 2)
    return np.r_[path, path[-1] + extra[:, None] * hd / np.linalg.norm(hd)]


def _extend_on_plan(path, plans, length):
    """Append the stitched planner route beyond the path's end (an ego that stopped for good has no heading of its
    own to extend along), then straight along the planner's heading."""
    pl = stitch_plan(plans) if plans and len(plans[0]) >= 2 else None
    if pl is None or len(pl) < 2:
        return None
    k = int(np.argmin(np.linalg.norm(pl - path[-1], axis=1)))
    ext = np.r_[path, pl[k + 1:]]
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ext, axis=0), axis=1))]
    full = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))][-1] + length
    return ext if seg[-1] >= full else _extend(ext, full - seg[-1])


def _densify(path, ds=0.5):
    dense = [path[0]]
    for a, b in zip(path[:-1], path[1:]):                     # ds steps before smoothing
        n = max(int(np.ceil(np.linalg.norm(b - a) / ds)), 1)
        dense += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(dense)


def stitch_plan(plans):
    """Planner points of consecutive frames (world, each ordered ahead) -> one ordered polyline. A point is appended
    when it lies STITCH_MIN.. ahead of the current end along the end tangent and within STITCH_DIST of the end."""
    out = [p for p in plans[0]]
    for pts in plans[1:]:
        for q in pts:
            e = out[-1]
            back = next((p for p in reversed(out[:-1]) if np.linalg.norm(e - p) >= 1.0), None)
            d = q - e
            if back is None:                                   # one point so far: accept the next one ahead
                ok = 0 < np.linalg.norm(d) < STITCH_DIST
            else:
                tg = (e - back) / np.linalg.norm(e - back)
                ok = d @ tg > STITCH_MIN and np.linalg.norm(d) < STITCH_DIST
            if ok:
                out.append(q)
    return np.array(out)


def read_route(route_dir):
    """Per 4 Hz frame: ego (x, y, yaw, v, length, width, speed limit), {actor id: (x, y, yaw, v, l, w, type)} and the
    planner route ahead (route_original in world x, y)."""
    frames = sorted(glob.glob(os.path.join(route_dir, "boxes", "*.json.gz")))
    ego, actors, plan = [], [], []
    for f in frames:
        boxes = _load(f)
        meas = _load(f.replace("/boxes/", "/measurements/"))
        acts = {}
        for b in boxes:
            m, (ex, ey) = b["matrix"], b["extent"][:2]
            row = (m[0][3], m[1][3], _yaw(m), float(b.get("speed", 0.0)), 2 * ex, 2 * ey)
            if b["class"] == "ego_car":
                e = row[:3] + (float(meas["speed"]),) + row[4:] + (float(meas["speed_limit"]),)
            elif b["class"] in TYPE:
                acts[b["id"]] = row + (TYPE[b["class"]],)
        ego.append(e)
        actors.append(acts)
        M = np.array(meas["ego_matrix"], np.float64)            # world from ego (PlanT inverts it for world -> ego)
        ro = np.array(meas["route_original"], np.float64).reshape(-1, 2)
        plan.append(ro @ M[:2, :2].T + M[:2, 3])
    return np.array(ego, np.float64), actors, plan


def make_window(token, town, ego, actors, plan, f0, out_dir):
    tf = np.arange(f0, f0 + WIN + 1) / SRC_HZ                    # source times in the window
    t = tf[0] + np.arange(T_STEPS) * DT

    # expert path: logged path from the window start until ROUTE_AHEAD m past its end (ego rebuild only)
    xy = np.stack([CubicSpline(tf, ego[f0:f0 + WIN + 1, c])(t) for c in (0, 1)], 1)   # raw ego, 10 Hz
    org = xy[0].copy()
    path = ego[f0:, :2] - org
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    s_end = seg[WIN]
    f_last = f0 + np.searchsorted(seg, s_end + ROUTE_AHEAD)     # source frames the expert path / plan reach to
    if seg[-1] < s_end + ROUTE_AHEAD:   # route ends soon after the window: extend it straight (lookahead only)
        ext = _extend(path, s_end + ROUTE_AHEAD - seg[-1])
        if ext is None:   # ego stands still at the log's end (stuck / timed out): continue along the planner route
            ext = _extend_on_plan(path, [p - org for p in plan[f0:] if len(p)], s_end + ROUTE_AHEAD - seg[-1])
        if ext is None:
            return "route too short"
        path = ext
        seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    path = path[: np.searchsorted(seg, s_end + ROUTE_AHEAD) + 1]
    expert_path = _smooth(_densify(path))

    # ego: the log is rebuilt, not copied. CARLA's longitudinal control hunts (speed swings of +-2 m/s
    # at ~1 s period in about half the routes, |a| up to 20 m/s^2) and the body yaw is not the travel
    # direction in turns, so neither replays in minisim's motion model. Instead: progress along the
    # route, smoothed over 1.1 s, re-integrated with minisim's own model and the route curvature ->
    # the expert actions replay it exactly, inside the action limits, and stay on the logged path.
    r = resample_polyline(expert_path, ROUTE_DS)
    ryaw, rcurv = polyline_frame(r, ROUTE_DS)
    rs = np.arange(len(r)) * ROUTE_DS
    s_raw = np.maximum.accumulate(project_numpy(r, xy[:, 0] - org[0], xy[:, 1] - org[1])[0])
    box = lambda q: np.convolve(np.pad(q, 5, mode="edge"), np.ones(11) / 11, mode="valid")   # noqa: E731
    s_s = box(s_raw)
    v_s = np.maximum(box(np.gradient(s_raw, DT)), 0.0)
    acc = np.diff(v_s) / DT
    sk = float(s_raw[0])
    st = [np.interp(sk, rs, r[:, 0]), np.interp(sk, rs, r[:, 1]), np.interp(sk, rs, np.unwrap(ryaw)), max(v_s[0], 0.0)]
    egolog = [st]
    for k in range(T_STEPS - 1):
        x_, y_, psi, v = egolog[-1]
        # feed-forward + PD on the smoothed progress: a clipped hard brake would otherwise overshoot
        u = acc[k] + KP * (s_s[k] - sk) + KD * (v_s[k] - v)
        v2 = float(np.clip(v + np.clip(u, *A_RANGE) * DT, 0.0, ACT.v_max))
        d = 0.5 * (v + v2) * DT
        kap = float(np.clip(np.interp(sk + 0.5 * d, rs, rcurv), -ACT.curv_scale, ACT.curv_scale))
        sk += d
        egolog.append([x_ + d * np.cos(psi + kap * d / 2), y_ + d * np.sin(psi + kap * d / 2), psi + kap * d, v2])
    egolog = np.array(egolog)
    dev = np.hypot(egolog[:, 0] - (xy[:, 0] - org[0]), egolog[:, 1] - (xy[:, 1] - org[1])).max()
    if dev > MAX_DEV:
        return "rebuilt ego too far from the log"

    # route: the planner's route_original of every frame from the window start on, stitched, extended back past the
    # start ego and straight past the data's end, cut ROUTE_AHEAD m past the rebuilt ego's end
    plans = [p - org for p in plan[f0:f_last + 1] if len(p)]
    if not plans or len(plans[0]) < 2:
        return "no planner route"
    pl = stitch_plan(plans)
    hd = (pl[1] - pl[0]) / max(np.linalg.norm(pl[1] - pl[0]), 1e-6)
    pl = np.r_[pl[0] - np.arange(ROUTE_BACK, 0.0, -1.0)[:, None] * hd, pl]
    pr = resample_polyline(_densify(pl), ROUTE_DS)
    s_end_r = float(project_numpy(pr, egolog[-1:, 0], egolog[-1:, 1])[0][0])
    if (len(pr) - 1) * ROUTE_DS < s_end_r + ROUTE_AHEAD:
        pl = _extend(pl, s_end_r + ROUTE_AHEAD - (len(pr) - 1) * ROUTE_DS)
        if pl is None:
            return "route too short"
    route = _smooth(_densify(pl))
    rseg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    route = route[: np.searchsorted(rseg, s_end_r + ROUTE_AHEAD) + 1]

    # agents: tracks present in the window, interpolated where both bracketing frames have them
    ids = {}
    for f in range(f0, f0 + WIN + 1):
        for k in actors[f]:
            ids[k] = ids.get(k, 0) + 1
    order = sorted(ids, key=lambda k: -ids[k])[:MAX_AGENTS]
    A = len(order)
    agents = np.zeros((A, T_STEPS, 5), np.float32)
    valid = np.zeros((A, T_STEPS), bool)
    asize = np.zeros((A, 2), np.float32)
    atype = np.zeros(A, np.int8)
    u = (t - tf[0]) * SRC_HZ                                     # position in source frames
    lo = np.minimum(np.floor(u).astype(int), WIN - 1)
    w = (u - lo)[:, None]
    for j, k in enumerate(order):
        rows = [actors[f0 + i].get(k) for i in range(WIN + 1)]
        have = np.array([r is not None for r in rows])
        R = np.array([r[:4] if r is not None else (0, 0, 0, 0) for r in rows], np.float64)
        R[have, 2] = np.unwrap(R[have, 2])
        # scenario actors wait at a holding spot and are teleported in: no interpolation across a jump
        step_ok = have[:-1] & have[1:] & (np.linalg.norm(np.diff(R[:, :2], axis=0), axis=1) < MAX_JUMP)
        ok = step_ok[lo]
        st = R[lo] * (1 - w) + R[lo + 1] * w
        agents[j, :, 0:2] = st[:, :2] - org
        agents[j, :, 2] = st[:, 2]
        agents[j, :, 3:5] = (R[lo + 1, :2] - R[lo, :2]) * SRC_HZ   # the logged 'speed' is 0 for some actors
        valid[j] = ok
        g = np.gradient(agents[j, :, 0:2], DT, axis=0)         # central difference inside a valid run
        inner = np.r_[False, ok[:-2] & ok[2:], False] & ok
        agents[j, inner, 3:5] = g[inner]
        first = next(r for r in rows if r is not None)
        asize[j], atype[j] = first[4:6], first[6]
    agents[~valid] = 0.0

    if A and _contact(egolog, ego[f0, 4:6], agents, valid, asize, shrink=CONTACT_SHRINK):
        return "logged contact"

    # crop around the ego AND the whole route: a policy faster than the expert drives past the expert's end
    # point, and off the crop counts as off road (it inflated BC off-road rates)
    xs = np.r_[egolog[:, 0], route[:, 0], expert_path[:, 0]] + org[0]
    ys = np.r_[egolog[:, 1], route[:, 1], expert_path[:, 1]] + org[1]
    raster, (rx, ry), res = _crop(town, xs.min() - MARGIN, xs.max() + MARGIN,
                                  ys.min() - MARGIN, ys.max() + MARGIN)
    meta = {"token": token, "scenario_type": "carla", "dt": DT, "T": T_STEPS,
            "road_key": token, "generator": "carla", "town": town, "origin": org.tolist(),
            "speed_limit": float(np.median(ego[f0:f0 + WIN + 1, 6]))}   # m/s, what the expert obeyed
    save_scenario(os.path.join(out_dir, token + ".npz"), meta, egolog, ego[f0, 4:6], route.astype(np.float32),
                  agents, valid, asize, atype, np.zeros((0, 0, 2), np.float32), np.zeros(0, np.int32),
                  raster, (rx - org[0], ry - org[1]), res, expert_path=expert_path.astype(np.float32))
    return "ok"


def extract_route(args):
    route_dir, out_dir, stride = args
    name = os.path.basename(route_dir)
    town = name.split("_")[0]
    town = {"Town10": "Town10HD"}.get(town, town)            # route dirs drop the HD
    if "snu_eng_upper" in name:                              # our SNU routes: "_Rep0_snu_eng_upper_drive_000_..."
        town = "snu_eng_upper"
    try:
        ego, actors, plan = read_route(route_dir)
        # an expert that never left its start (12-04: bay starts boxed in by parked cars, AgentBlocked at 0 %)
        # would only teach standing still: drop the whole route
        step = np.linalg.norm(np.diff(ego[:, :2], axis=0), axis=1)
        if step.sum() < 5.0:
            return name, {"_": "expert never moved"}
        # a route that ended standing (AgentBlocked after a bus / an oncoming car among parked rows, 12-05): keep
        # 5 s of the final stop, not the minutes until the evaluator gave up
        last = int(np.nonzero(step > 0.02)[0][-1]) + 1
        keep = last + 5 * SRC_HZ + 1
        if keep < len(ego):
            ego, actors, plan = ego[:keep], actors[:keep], plan[:keep]
        res = {}
        for f0 in range(0, len(ego) - WIN, stride):
            token = f"{os.path.basename(os.path.dirname(route_dir))}__{name}__{f0:04d}"
            res[token] = make_window(token, town, ego, actors, plan, f0, out_dir)
        return name, res
    except Exception as e:                                     # noqa: BLE001
        return name, {"_": f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="<dataset>/data (scenario type dirs / route dirs)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stride", type=int, default=40, help="source frames between window starts (10 s)")
    ap.add_argument("--limit", type=int, default=0, help="first N routes only")
    ap.add_argument("--accel-range", default="", help="lo,hi rebuilt-ego accel [m/s^2], e.g. -6,2.2 (the zoox chain)")
    ap.add_argument("--contact-shrink", type=float, default=0.0,
                    help="m off both boxes (length, width) for the logged-contact drop: close passes stay, real hits go")
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    global A_RANGE, CONTACT_SHRINK
    CONTACT_SHRINK = A.contact_shrink
    if A.accel_range:                                  # forked workers inherit it
        A_RANGE = tuple(float(x) for x in A.accel_range.split(","))
    routes = sorted(d for d in glob.glob(os.path.join(A.data, "*", "*")) if os.path.isdir(os.path.join(d, "boxes")))
    if A.limit:
        routes = routes[:A.limit]
    ok, why = 0, {}
    with ProcessPoolExecutor(max_workers=A.workers) as ex:
        futs = [ex.submit(extract_route, (r, A.out, A.stride)) for r in routes]
        for n, fut in enumerate(as_completed(futs), 1):
            name, res = fut.result()
            for tok, st in res.items():
                ok += st == "ok"
                if st != "ok":
                    why[st.splitlines()[0]] = why.get(st.splitlines()[0], 0) + 1
            if n % 50 == 0:
                print(f"  {n}/{len(routes)} routes, {ok} windows")
    print(f"wrote {ok} windows from {len(routes)} routes to {A.out}; skipped: {why}")


if __name__ == "__main__":
    main()
