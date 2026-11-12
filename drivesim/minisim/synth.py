"""Synthetic nuPlan-like scenarios.

Five situations, 15 s each at 10 Hz. The road is a gently curving ribbon of two or three lanes with
a shoulder; the other agents travel along their lanes on fixed logs; the ego is driven by an expert
that is deliberately *not* the simulator's motion model:

  * a rear-axle bicycle model with a 2.8 m wheelbase,
  * pure-pursuit lane keeping on the route,
  * IDM car following on whatever is ahead on the route,
  * and a little position noise on the recorded path.

The log therefore has to be inverted to recover the expert's actions, exactly as a real log does.
That inversion is approximate, and the validator measures by how much.

Everything is generated in road coordinates (arclength s, lateral offset) and converted to world
coordinates at the end: that keeps the car-following search O(1) instead of a projection per step.
"""
import math
import os

import numpy as np

from .scenario import save_scenario

# --- the world box of the drivable raster, and the road
RES = 0.25
X0, X1 = -15.0, 255.0
Y0, Y1 = -22.0, 22.0
W_PX = int(round((X1 - X0) / RES))
H_PX = int(round((Y1 - Y0) / RES))
ROAD_LEN = 300.0                 # lanes and route run this far, so a 50 m lookahead never runs out
RASTER_LEN = 262.0               # the raster only has to cover where the car and its rays go
DS = 0.25
LANE_W = 3.5
SHOULDER = 1.5

# --- the ego and the expert that drives it
EGO_L, EGO_W = 4.6, 2.0
WHEELBASE = 2.8
IDM_A, IDM_B, IDM_S0, IDM_T = 1.6, 2.2, 2.5, 1.4
ACC_MIN, ACC_MAX = -5.0, 2.5
POS_NOISE = 0.005                # metres, on the recorded path

TYPES = ("follow", "stop", "cutin", "overtake", "free")
DEFAULT_COUNTS = {"follow": 400, "stop": 270, "cutin": 220, "overtake": 210, "free": 200}
N_ROADS = 60
MAX_AGENTS = 12

# Clearance the logged scene must keep, in metres. Merely not overlapping is not enough: the
# judges see the ego one simulator step away from the log (millimetres), and in float32 rather
# than the float64 these boxes are built in, so a scenario that clears by 0.002 m here can be
# judged a collision there -- which fails validate_data.py on data that is in fact fine.
CLEARANCE = 0.15


# ----------------------------------------------------------------------------- the road
def road_template(idx):
    """One road: a centreline with sinusoidal curvature, lanes, and the drivable raster."""
    rng = np.random.default_rng(10_000 + idx)
    n_lanes = int(rng.integers(2, 4))
    half_car = n_lanes * LANE_W / 2
    half_all = half_car + SHOULDER
    s = np.arange(0.0, ROAD_LEN + DS, DS)

    for attempt in range(8):
        amp = float(rng.uniform(0.0005, 0.0035)) * (0.6 ** attempt)
        per = float(rng.uniform(200.0, 400.0))
        phi = float(rng.uniform(0.0, 2 * math.pi))
        yaw = float(rng.uniform(-0.04, 0.04)) + np.cumsum(amp * np.sin(2 * math.pi * s / per + phi)) * DS
        x = np.cumsum(np.cos(yaw)) * DS
        y = np.cumsum(np.sin(yaw)) * DS
        m = s <= RASTER_LEN
        y = y - 0.5 * (y[m].min() + y[m].max())
        x = x - x[0]
        if (y[m].min() - half_all > Y0 + 0.5 and y[m].max() + half_all < Y1 - 0.5
                and x[m].max() < X1 - 1.0):
            break

    road = {"key": f"road_{idx:03d}", "n_lanes": n_lanes, "s": s, "x": x, "y": y, "yaw": yaw,
            "half_car": half_car, "half_all": half_all,
            "lane_off": tuple((j - (n_lanes - 1) / 2) * LANE_W for j in range(n_lanes))}
    road["raster"] = _rasterise(road)
    road["lanes"] = np.stack([_to_world(road, s, np.full_like(s, o))[0:2] for o in road["lane_off"]])
    road["lanes"] = np.transpose(road["lanes"], (0, 2, 1)).astype(np.float32)
    return road


def _rasterise(road):
    """Fill the drivable ribbon: 1 on the shoulder, 2 on the carriageway."""
    r = np.zeros((H_PX, W_PX), np.uint8)
    ss = np.arange(0.0, RASTER_LEN, 0.1)
    cx = np.interp(ss, road["s"], road["x"])
    cy = np.interp(ss, road["s"], road["y"])
    cyaw = np.interp(ss, road["s"], road["yaw"])
    nx, ny = -np.sin(cyaw), np.cos(cyaw)
    for half, val in ((road["half_all"], 1), (road["half_car"], 2)):
        ll = np.arange(-half, half + 0.05, 0.1)
        px = cx[:, None] + nx[:, None] * ll[None, :]
        py = cy[:, None] + ny[:, None] * ll[None, :]
        ix = np.floor((px - X0) / RES).astype(np.int32)
        iy = np.floor((py - Y0) / RES).astype(np.int32)
        ok = (ix >= 0) & (ix < W_PX) & (iy >= 0) & (iy < H_PX)
        r[iy[ok], ix[ok]] = val
    return r


def _to_world(road, s, off):
    """Road coordinates -> world. Returns x, y and the centreline heading at s."""
    cx = np.interp(s, road["s"], road["x"])
    cy = np.interp(s, road["s"], road["y"])
    cyaw = np.interp(s, road["s"], road["yaw"])
    return cx - np.sin(cyaw) * off, cy + np.cos(cyaw) * off, cyaw


def _smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


# ----------------------------------------------------------------------------- the other agents
def _agent(road, s0, v, off, T, dt, length, width, atype=0, brake=None, cutin=None):
    """One agent's log, built in road coordinates then converted to world."""
    t = np.arange(T) * dt
    if brake is not None:
        t_b, decel, v_end = brake
        vv = np.clip(np.where(t < t_b, v, v - decel * (t - t_b)), v_end, None)
    else:
        vv = np.full(T, float(v))
    s = s0 + np.concatenate([[0.0], np.cumsum(0.5 * (vv[:-1] + vv[1:]) * dt)])
    offs = np.full(T, float(off))
    if cutin is not None:
        t_c, dur, off_to = cutin
        offs = off + (off_to - off) * _smoothstep((t - t_c) / dur)
    x, y, cyaw = _to_world(road, s, offs)
    doff = np.gradient(offs, dt)
    yaw = cyaw + np.arctan2(doff, np.maximum(vv, 0.3))
    vx = np.gradient(x, dt)
    vy = np.gradient(y, dt)
    if atype == 3 or (brake is None and v == 0.0):
        vx[:] = 0.0
        vy[:] = 0.0
    return {"x": x, "y": y, "yaw": yaw, "vx": vx, "vy": vy, "s": s, "off": offs,
            "length": length, "width": width, "type": atype, "v": vv}


def _car_size(rng):
    if rng.random() < 0.12:
        return float(rng.uniform(8.0, 10.5)), float(rng.uniform(2.4, 2.6))
    return float(rng.uniform(4.2, 5.2)), float(rng.uniform(1.8, 2.1))


def _build_agents(road, stype, ego_lane, s_ego0, v_ego, T, dt, rng):
    """The agents for one situation, plus the lateral offset profile of the ego's route."""
    lanes = road["lane_off"]
    ego_off = lanes[ego_lane]
    others = [j for j in range(len(lanes)) if j != ego_lane]
    ag = []
    route_off = None

    if stype == "follow":
        gap = float(rng.uniform(18.0, 32.0))
        v_lead = v_ego * float(rng.uniform(0.95, 1.1))
        L, Wd = _car_size(rng)
        ag.append(_agent(road, s_ego0 + gap, v_lead, ego_off, T, dt, L, Wd,
                         brake=(float(rng.uniform(3.5, 7.0)), float(rng.uniform(2.0, 3.4)),
                                float(rng.uniform(0.0, 3.0)))))
    elif stype == "stop":
        # A queue, laid out from its head backwards. The centre-to-centre spacing has to be the two
        # half-lengths plus a bumper gap: using one car's own length for the whole offset puts a
        # long vehicle on top of its neighbour.
        s_q = s_ego0 + float(rng.uniform(62.0, 105.0))
        prev_len = None
        for _ in range(int(rng.integers(3, 6))):
            L, Wd = _car_size(rng)
            if prev_len is not None:
                s_q -= 0.5 * (prev_len + L) + float(rng.uniform(1.5, 3.0))
            ag.append(_agent(road, s_q, 0.0, ego_off, T, dt, L, Wd))
            prev_len = L
    elif stype == "cutin":
        src = int(rng.choice(others))
        t_c = float(rng.uniform(2.5, 6.0))
        lead_gap = float(rng.uniform(10.0, 22.0))
        L, Wd = _car_size(rng)
        ag.append(_agent(road, s_ego0 + lead_gap, v_ego * float(rng.uniform(0.75, 0.95)),
                         lanes[src], T, dt, L, Wd,
                         cutin=(t_c, float(rng.uniform(2.0, 3.2)), ego_off)))
    elif stype == "overtake":
        gap = float(rng.uniform(25.0, 45.0))
        L, Wd = _car_size(rng)
        ag.append(_agent(road, s_ego0 + gap, float(rng.uniform(2.0, 5.5)), ego_off, T, dt, L, Wd))
        # the route goes round it: out into a neighbouring lane and back
        tgt = lanes[min(others, key=lambda j: abs(lanes[j] - ego_off))]
        a0 = s_ego0 + gap - float(rng.uniform(22.0, 32.0))
        a1 = a0 + 28.0
        b0 = a1 + float(rng.uniform(28.0, 45.0))
        b1 = b0 + 30.0
        route_off = lambda s: (ego_off + (tgt - ego_off) * (_smoothstep((s - a0) / (a1 - a0))
                                                            - _smoothstep((s - b0) / (b1 - b0))))

    # background traffic in the other lanes, and the odd static object on the shoulder.
    # Keep it clear of anything already in the same lane, or two cars end up drawn on top of
    # each other; _agents_disjoint below is the backstop if this does not find room.
    for _ in range(int(rng.integers(1, 4))):
        if not others:
            break
        j = int(rng.choice(others))
        L, Wd = _car_size(rng)
        taken = [a["s"][0] for a in ag if abs(a["off"][0] - lanes[j]) < 1.0]
        for _try in range(12):
            s_b = s_ego0 + float(rng.uniform(-40.0, 90.0))
            if all(abs(s_b - s_o) > 18.0 for s_o in taken):
                break
        ag.append(_agent(road, s_b, v_ego * float(rng.uniform(0.8, 1.3)), lanes[j], T, dt, L, Wd))
    if rng.random() < 0.25:
        side = road["half_car"] + SHOULDER * 0.6
        ag.append(_agent(road, s_ego0 + float(rng.uniform(30.0, 120.0)), 0.0,
                         float(rng.choice([-side, side])), T, dt, 1.0, 1.0, atype=3))

    if stype == "free":
        ag = [a for a in ag if abs(a["off"][0] - ego_off) > 1.0]
    if route_off is None:
        route_off = lambda s: np.full_like(np.asarray(s, np.float64), ego_off)
    return ag[:MAX_AGENTS], route_off


# ----------------------------------------------------------------------------- the expert
def _project_near(route_xy, s_hint, x, y):
    """Arclength of the nearest route sample to (x, y), searched near ``s_hint``."""
    i0 = max(0, int(s_hint / DS) - 40)
    i1 = min(len(route_xy), i0 + 120)
    seg = route_xy[i0:i1]
    d2 = (seg[:, 0] - x) ** 2 + (seg[:, 1] - y) ** 2
    return (i0 + int(d2.argmin())) * DS


def _simulate_expert(road, route_xy, route_off_at, agents, s0, v0, v_des, T, dt, rng):
    """Drive the ego with the rear-axle model; return the box-centre path and the speed profile."""
    cx, cy, cyaw = _to_world(road, np.array([s0]), np.array([route_off_at(s0)]))
    th = float(cyaw[0])
    # the rear axle sits WHEELBASE/2 behind the box centre
    rx = float(cx[0]) - math.cos(th) * WHEELBASE / 2
    ry = float(cy[0]) - math.sin(th) * WHEELBASE / 2
    v = float(v0)
    px, py = np.zeros(T), np.zeros(T)
    s_hint = s0
    for t in range(T):
        bx = rx + math.cos(th) * WHEELBASE / 2
        by = ry + math.sin(th) * WHEELBASE / 2
        px[t], py[t] = bx, by
        if t == T - 1:
            break
        s_ego = _project_near(route_xy, s_hint, bx, by)
        s_hint = s_ego

        # --- longitudinal: IDM on the nearest thing ahead on the route
        a_free = IDM_A * (1.0 - (v / max(v_des, 0.5)) ** 4)
        acc = a_free
        for ag in agents:
            if ag["type"] == 3 and abs(ag["off"][t] - route_off_at(s_ego)) > 1.6:
                continue
            if abs(ag["off"][t] - route_off_at(ag["s"][t])) > 2.2:
                continue
            gap = ag["s"][t] - s_ego - 0.5 * (EGO_L + ag["length"])
            if not (0.0 < ag["s"][t] - s_ego < 130.0):
                continue
            dv = v - ag["v"][t]
            star = IDM_S0 + max(0.0, v * IDM_T + v * dv / (2 * math.sqrt(IDM_A * IDM_B)))
            acc = min(acc, a_free - IDM_A * (star / max(gap, 0.8)) ** 2)
        acc = float(np.clip(acc, ACC_MIN, ACC_MAX))

        # --- lateral: pure pursuit on the route
        ld = 4.0 + 0.6 * v
        tx = np.interp(min(s_ego + ld, ROAD_LEN), np.arange(len(route_xy)) * DS, route_xy[:, 0])
        ty = np.interp(min(s_ego + ld, ROAD_LEN), np.arange(len(route_xy)) * DS, route_xy[:, 1])
        alpha = math.atan2(ty - ry, tx - rx) - th
        alpha = math.atan2(math.sin(alpha), math.cos(alpha))
        delta = math.atan2(2.0 * WHEELBASE * math.sin(alpha), max(ld, 1.0))
        delta = float(np.clip(delta, -0.5, 0.5))

        v_next = max(0.0, v + acc * dt)
        d = 0.5 * (v + v_next) * dt
        rx += d * math.cos(th)
        ry += d * math.sin(th)
        th += d * math.tan(delta) / WHEELBASE
        v = v_next
    return px, py


def _log_from_path(px, py, dt, rng, moving_eps=0.5):
    """Turn a path into a log: position noise, speed by central difference, heading from geometry.

    The heading comes from the path's own tangent, so the recovered curvature stays well defined
    when the car barely moves; where the car is almost stopped the previous heading is carried
    forward and no noise is added.
    """
    T = len(px)
    d_true = np.hypot(np.diff(px), np.diff(py))
    nx = px + rng.normal(0.0, POS_NOISE, T)
    ny = py + rng.normal(0.0, POS_NOISE, T)
    fast = np.concatenate([d_true / dt > moving_eps, [False]])
    nx = np.where(fast, nx, px)
    ny = np.where(fast, ny, py)

    d = np.hypot(np.diff(nx), np.diff(ny))
    v = np.empty(T)
    v[1:-1] = (d[:-1] + d[1:]) / (2 * dt)
    v[0] = d[0] / dt
    v[-1] = d[-1] / dt

    psi = np.empty(T)
    tang = np.arctan2(np.diff(ny), np.diff(nx))
    psi[:-1] = tang
    psi[-1] = tang[-1]
    last = psi[0]
    for t in range(T):
        if t < T - 1 and fast[t]:
            last = psi[t]
        else:
            psi[t] = last
    return np.stack([nx, ny, psi, v], 1).astype(np.float32)


# ----------------------------------------------------------------------------- checks
def _agents_disjoint(agents, clearance=CLEARANCE):
    """No two agents may come within ``clearance`` of each other at any step.

    Otherwise the scene draws cars inside cars, or a hair apart, which looks like a bug in the
    video even when the boxes technically miss. Pairs whose lateral tracks never come close are
    skipped, which rules out most of them before any geometry is computed.
    """
    from .geometry import obb_overlap
    import torch
    t = lambda a, k: torch.from_numpy(a[k].astype(np.float32))
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            A, B = agents[i], agents[j]
            clear = 0.5 * (A["width"] + B["width"]) + 2 * clearance + 0.2
            if np.abs(A["off"] - B["off"]).min() > clear:
                continue
            # grow one box by the clearance in every direction: an overlap then means the real
            # boxes come closer than that
            if bool(obb_overlap(t(A, "x"), t(A, "y"), t(A, "yaw"),
                                torch.tensor(float(A["length"]) + 2 * clearance),
                                torch.tensor(float(A["width"]) + 2 * clearance),
                                t(B, "x"), t(B, "y"), t(B, "yaw"),
                                torch.tensor(float(B["length"])), torch.tensor(float(B["width"]))).any()):
                return False
    return True


def _log_is_clean(road, ego, agents, clearance=CLEARANCE):
    """The logged ego must clear everyone and stay on the drivable area. Otherwise: resample.

    ``clearance`` is what keeps this agreeing with the simulator's judges, which see the ego a
    simulator step away from the log and in a narrower float type. See :data:`CLEARANCE`.
    """
    from .geometry import box_corners, obb_overlap
    import torch
    x = torch.from_numpy(ego[:, 0])
    y = torch.from_numpy(ego[:, 1])
    yaw = torch.from_numpy(ego[:, 2])
    c = box_corners(x, y, yaw, EGO_L, EGO_W).numpy()
    ix = np.floor((c[..., 0] - X0) / RES).astype(np.int32)
    iy = np.floor((c[..., 1] - Y0) / RES).astype(np.int32)
    if (ix < 0).any() or (ix >= W_PX).any() or (iy < 0).any() or (iy >= H_PX).any():
        return False
    if not (road["raster"][iy, ix] >= 1).all():
        return False
    for ag in agents:
        hit = obb_overlap(x, y, yaw,
                          torch.tensor(EGO_L + 2 * clearance), torch.tensor(EGO_W + 2 * clearance),
                          torch.from_numpy(ag["x"].astype(np.float32)),
                          torch.from_numpy(ag["y"].astype(np.float32)),
                          torch.from_numpy(ag["yaw"].astype(np.float32)),
                          torch.tensor(float(ag["length"])), torch.tensor(float(ag["width"])))
        if bool(hit.any()):
            return False
    return True


# ----------------------------------------------------------------------------- one scenario
def make_scenario(token, stype, road, seed, T=151, dt=0.1, data_seed=None):
    """Build one scenario, resampling until the logged ego is clean. Returns the arrays to save."""
    for attempt in range(40):
        rng = np.random.default_rng(seed * 131 + attempt)
        ego_lane = int(rng.integers(0, road["n_lanes"]))
        s0 = float(rng.uniform(6.0, 14.0))
        v0 = float(rng.uniform(5.5, 13.0))
        v_des = float(np.clip(v0 * rng.uniform(0.95, 1.35), 6.0, 14.0))
        agents, route_off_at = _build_agents(road, stype, ego_lane, s0, v0, T, dt, rng)

        rs = np.arange(0.0, ROAD_LEN + DS, DS)
        rx, ry, _ = _to_world(road, rs, route_off_at(rs))
        route_xy = np.stack([rx, ry], 1)

        px, py = _simulate_expert(road, route_xy, route_off_at, agents, s0, v0, v_des, T, dt, rng)
        if np.hypot(px - px[0], py - py[0]).max() > 215.0:
            continue
        ego = _log_from_path(px, py, dt, rng)
        if not _agents_disjoint(agents):
            continue
        if not _log_is_clean(road, ego, agents):
            continue

        A = len(agents)
        aa = np.zeros((A, T, 5), np.float32)
        av = np.ones((A, T), np.bool_)
        asz = np.zeros((A, 2), np.float32)
        aty = np.zeros(A, np.int8)
        for j, ag in enumerate(agents):
            aa[j, :, 0], aa[j, :, 1], aa[j, :, 2] = ag["x"], ag["y"], ag["yaw"]
            aa[j, :, 3], aa[j, :, 4] = ag["vx"], ag["vy"]
            asz[j] = (ag["length"], ag["width"])
            aty[j] = ag["type"]
        meta = {"token": token, "scenario_type": stype, "dt": dt, "T": T,
                "road_key": road["key"], "n_lanes": road["n_lanes"], "ego_lane": ego_lane,
                "generator": "synth", "seed": int(seed), "attempt": attempt,
                # the seed of the dataset as a whole, as opposed to this scenario's own:
                # it is what tells two generated sets apart
                "data_seed": None if data_seed is None else int(data_seed)}
        return dict(meta=meta, ego=ego, ego_size=(EGO_L, EGO_W), route=route_xy.astype(np.float32),
                    agents=aa, agents_valid=av, agents_size=asz, agents_type=aty,
                    lanes=road["lanes"], lanes_len=[road["lanes"].shape[1]] * road["lanes"].shape[0],
                    drivable=road["raster"], raster_origin=(X0, Y0), raster_res=RES)
    raise RuntimeError(f"{token}: no clean {stype} scenario after 40 attempts")


def generate(out_dir, counts=None, seed=7, prefix=None, verbose=True, n_roads=N_ROADS):
    """Write a whole dataset. ``prefix`` defaults to ``synth_s<seed>``."""
    counts = dict(counts or DEFAULT_COUNTS)
    prefix = prefix or f"synth_s{seed}"
    os.makedirs(out_dir, exist_ok=True)
    roads = [road_template(i) for i in range(max(1, n_roads))]
    if verbose:
        print(f"  {len(roads)} road templates, raster {H_PX}x{W_PX} at {RES} m")
    order = []
    for ty in TYPES:
        order += [ty] * counts.get(ty, 0)
    rng = np.random.default_rng(seed)
    rng.shuffle(order)
    written = []
    for i, ty in enumerate(order):
        token = f"{prefix}_{i:05d}"
        d = make_scenario(token, ty, roads[i % len(roads)], seed * 1_000_003 + i, data_seed=seed)
        save_scenario(os.path.join(out_dir, token + ".npz"), **d)
        written.append(token)
        if verbose and (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(order)} scenarios")
    return written
