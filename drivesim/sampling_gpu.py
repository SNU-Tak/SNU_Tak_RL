"""Batched GPU port of the SNU sampling planner (github.com/SNU-Tak/snu_taxi_sampling_planner d09c0b4, planner.py +
collision.py + lattice.py + geometry.py + snu_taxi_actuation tracking.py) for the RL expert guide (ours, 2026-12-06).

One call plans B envs at once; same Params, same logic, float64. Per-env state (previous target offset, previous
accel / time, last time each object moved) lives in tensors. The reference line of each env is built at reset by
the original geometry.RefLine (CPU, once per episode) and kept padded on the GPU. Parity with the CPU planner:
test_sampling_gpu.py.
"""
import math
import sys

import numpy as np
import torch

import os

# snu_taxi_sampling_planner / snu_taxi_actuation / snu_taxi_offline_route checkouts (tools/get_planner.sh)
ROOT = os.environ.get("SAMPLING_PLANNER_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "snu_taxi"))
if not os.path.isdir(f"{ROOT}/snu_taxi_sampling_planner"):
    raise ImportError(f"sampling planner not found under {ROOT}: run tools/get_planner.sh or set SAMPLING_PLANNER_ROOT")
sys.path[:0] = [f"{ROOT}/snu_taxi_sampling_planner", f"{ROOT}/snu_taxi_actuation"]
from snu_taxi_sampling_planner.geometry import RefLine  # noqa: E402
from snu_taxi_sampling_planner.planner import Params  # noqa: E402

F = torch.float32 if os.environ.get("SAMPLING_GPU_F32") == "1" else torch.float64
INF = float("inf")


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def interp(xq, xp, fp):
    """Batched np.interp: xq (B, ...), xp / fp (B, R) increasing xp; clamps at the ends."""
    B = xp.shape[0]
    q = xq.reshape(B, -1)
    i = torch.searchsorted(xp, q.contiguous()).clamp(1, xp.shape[1] - 1)
    x0, x1 = xp.gather(1, i - 1), xp.gather(1, i)
    f0, f1 = fp.gather(1, i - 1), fp.gather(1, i)
    w = ((q - x0) / (x1 - x0).clamp(min=1e-12)).clamp(0.0, 1.0)
    return (f0 + w * (f1 - f0)).reshape(xq.shape)


def corners(x, y, yaw, hl, hw):
    """(..., 4, 2) box corners, the order of lattice.footprint_corners."""
    c, s = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]
    sx = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=F, device=x.device)
    sy = torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=F, device=x.device)
    lx = torch.as_tensor(hl, dtype=F, device=x.device)[..., None] * sx
    ly = torch.as_tensor(hw, dtype=F, device=x.device)[..., None] * sy
    return torch.stack([x[..., None] + c * lx - s * ly, y[..., None] + s * lx + c * ly], -1)


def sat(a, b):
    """collision.boxes_overlap for (P, 4, 2) quads."""
    hit = torch.ones(a.shape[0], dtype=torch.bool, device=a.device)
    for poly in (a, b):
        for k in (0, 1):
            e = poly[:, k + 1] - poly[:, k]
            n = torch.stack([-e[:, 1], e[:, 0]], -1)[:, None, :]
            pa, pb = (a * n).sum(-1), (b * n).sum(-1)
            hit &= ~((pa.amax(1) < pb.amin(1)) | (pb.amax(1) < pa.amin(1)))
    return hit


class Ref:
    """Padded reference lines (B, R): s, x, y, theta, kappa; length (B,). update() rewrites single rows."""

    def __init__(self, lines, dev, R=None):
        R = max(R or 0, max(len(l.s) for l in lines))
        self.R, self.dev = R, dev

        def pad(a, inc=False):
            out = np.empty(R)
            out[:len(a)] = a
            out[len(a):] = a[-1] + (np.arange(1, R - len(a) + 1) * 1e-6 if inc else 0.0)
            return out
        self.s = torch.tensor(np.stack([pad(l.s, True) for l in lines]), dtype=F, device=dev)
        self.x = torch.tensor(np.stack([pad(l.x) for l in lines]), dtype=F, device=dev)
        self.y = torch.tensor(np.stack([pad(l.y) for l in lines]), dtype=F, device=dev)
        self.th = torch.tensor(np.stack([pad(l.theta) for l in lines]), dtype=F, device=dev)
        self.k = torch.tensor(np.stack([pad(l.kappa) for l in lines]), dtype=F, device=dev)
        self.n = torch.tensor([len(l.s) for l in lines], device=dev)
        self.length = torch.tensor([l.length for l in lines], dtype=F, device=dev)

    def update(self, idx, lines):
        """Rows idx <- lines; False when a line is longer than the capacity (rebuild needed)."""
        if any(len(l.s) > self.R for l in lines):
            return False
        R = self.R

        def pad(a, inc=False):
            out = np.empty(R)
            out[:len(a)] = a
            out[len(a):] = a[-1] + (np.arange(1, R - len(a) + 1) * 1e-6 if inc else 0.0)
            return out
        i = torch.as_tensor(list(idx), device=self.dev, dtype=torch.long)
        for name, key, inc in (("s", "s", True), ("x", "x", False), ("y", "y", False), ("th", "theta", False), ("k", "kappa", False)):
            getattr(self, name)[i] = torch.tensor(np.stack([pad(getattr(l, key), inc) for l in lines]), dtype=F, device=self.dev)
        self.n[i] = torch.tensor([len(l.s) for l in lines], device=self.dev)
        self.length[i] = torch.tensor([l.length for l in lines], dtype=F, device=self.dev)
        return True

    def at(self, s):
        s = torch.minimum(s.clamp(min=0.0), self.length.view(-1, *([1] * (s.dim() - 1))))
        return interp(s, self.s, self.x), interp(s, self.s, self.y), interp(s, self.s, self.th), interp(s, self.s, self.k)

    def to_xy(self, s, d):
        x, y, th, _ = self.at(s)
        L = self.length.view(-1, *([1] * (s.dim() - 1)))
        over = (s - L).clamp(min=0.0) + s.clamp(max=0.0)
        return x + over * torch.cos(th) - d * torch.sin(th), y + over * torch.sin(th) + d * torch.cos(th)

    def project(self, px, py):
        """(B, P) points -> s, d (nearest segment, left = +d), as RefLine.project."""
        ax, ay = self.x[:, None, :-1], self.y[:, None, :-1]
        bx, by = self.x[:, None, 1:] - ax, self.y[:, None, 1:] - ay
        valid = (torch.arange(self.x.shape[1] - 1, device=px.device)[None] < (self.n - 1)[:, None])[:, None, :]
        L2 = (bx * bx + by * by).clamp(min=1e-12)
        t = (((px[..., None] - ax) * bx + (py[..., None] - ay) * by) / L2).clamp(0.0, 1.0)
        qx, qy = ax + t * bx, ay + t * by
        d2 = ((px[..., None] - qx) ** 2 + (py[..., None] - qy) ** 2).masked_fill(~valid, INF)
        i = d2.argmin(-1, keepdim=True)
        g = lambda a: a.expand(-1, px.shape[1], -1).gather(2, i)[..., 0]  # noqa: E731
        s = g(self.s[:, None, :-1]) + t.gather(2, i)[..., 0] * torch.sqrt(g(L2))
        cross = g(bx) * (py - g(ay)) - g(by) * (px - g(ax))
        dist = torch.sqrt(d2.gather(2, i)[..., 0])
        return s, torch.where(cross < 0, -dist, dist)


class BatchedSamplingPlanner:
    def __init__(self, drivable, num_envs, max_objects, device="cuda", params=None):
        self.p = p = params or Params()
        self.dev, self.B, self.M = torch.device(device), num_envs, max_objects
        dg = drivable
        dg.clearance(0.0, 0.0)
        self.grid = torch.tensor(dg.grid, device=self.dev)
        self.clear = torch.tensor(dg._clearance_grid(1.25), dtype=F, device=self.dev)
        self.gx0, self.gy0, self.gres, self.gw, self.gh = dg.x0, dg.y0, dg.res, dg.w, dg.h
        self.dT = torch.tensor(np.asarray(p.d_targets, float), dtype=F, device=self.dev)
        self.lc = torch.tensor(np.asarray(p.lc_times, float), dtype=F, device=self.dev)
        horizon_m = max(p.horizon_s * p.v_nom, 40.0)
        self.s_rel = torch.arange(0.0, horizon_m + 1e-9, 0.5, dtype=F, device=self.dev)
        self.ref = None
        z = lambda: torch.zeros(num_envs, dtype=F, device=self.dev)  # noqa: E731
        self.prev_target, self.prev_accel, self.prev_time = z(), z(), torch.full((num_envs,), float("nan"), dtype=F, device=self.dev)
        self.last_moving = torch.full((num_envs, max_objects), -1e9, dtype=F, device=self.dev)
        self.lines = [None] * num_envs

    # ---------------------------------------------------------------- state
    def reset(self, env_idx, routes):
        """New episodes: env_idx (list), routes (list of (R, 2) map-frame route polylines)."""
        for k, r in zip(env_idx, routes):
            self.lines[k] = RefLine(r)
        idx = torch.as_tensor(list(env_idx), device=self.dev, dtype=torch.long)
        self.prev_target[idx], self.prev_accel[idx] = 0.0, 0.0
        self.prev_time[idx] = float("nan")
        self.last_moving[idx] = -1e9
        if all(l is not None for l in self.lines):
            new = [self.lines[k] for k in env_idx]
            if self.ref is None or not self.ref.update(env_idx, new):
                self.ref = Ref(self.lines, self.dev, R=int(1.5 * max(len(l.s) for l in self.lines)))

    # ---------------------------------------------------------------- drivable
    def _contains(self, x, y):
        c = torch.floor((x - self.gx0) / self.gres).long()
        r = torch.floor((y - self.gy0) / self.gres).long()
        ok = (c >= 0) & (c < self.gw) & (r >= 0) & (r < self.gh)
        return ok & self.grid[r.clamp(0, self.gh - 1), c.clamp(0, self.gw - 1)]

    def _clearance(self, x, y):
        fc = (x - self.gx0) / self.gres - 0.5
        fr = (y - self.gy0) / self.gres - 0.5
        c0, r0 = torch.floor(fc).long(), torch.floor(fr).long()
        tc, tr = fc - c0, fr - r0

        def at(r, c):
            ok = (c >= 0) & (c < self.gw) & (r >= 0) & (r < self.gh)
            return torch.where(ok, self.clear[r.clamp(0, self.gh - 1), c.clamp(0, self.gw - 1)], torch.zeros_like(x))
        val = (1 - tr) * ((1 - tc) * at(r0, c0) + tc * at(r0, c0 + 1)) + tr * ((1 - tc) * at(r0 + 1, c0) + tc * at(r0 + 1, c0 + 1))
        return torch.where(self._contains(x, y), val, torch.zeros_like(val))

    # ---------------------------------------------------------------- lattice
    def _paths(self, s0, d0, dd0, v):
        B = self.B
        L = (self.lc[None] * v.clamp(min=2.0)[:, None])                          # (B, 3)
        nd, nl = len(self.dT), L.shape[1]
        dT = self.dT[None, :, None].expand(B, nd, nl).reshape(B, -1)
        L = L[:, None, :].expand(B, nd, nl).reshape(B, -1).clamp(min=1e-3)       # (B, N)
        Mx = torch.stack([torch.stack([L ** 3, L ** 4, L ** 5], -1),
                          torch.stack([3 * L ** 2, 4 * L ** 3, 5 * L ** 4], -1),
                          torch.stack([6 * L, 12 * L ** 2, 20 * L ** 3], -1)], -2)
        rhs = torch.stack([dT - d0[:, None] - dd0[:, None] * L, -dd0[:, None].expand_as(L), torch.zeros_like(L)], -1)
        a = torch.linalg.solve(Mx, rhs[..., None])[..., 0]
        s = torch.minimum(self.s_rel[None, None], L[..., None])                  # (B, N, K)
        d = d0[:, None, None] + dd0[:, None, None] * s + a[..., 0:1] * s ** 3 + a[..., 1:2] * s ** 4 + a[..., 2:3] * s ** 5
        sq = (s0[:, None] + self.s_rel[None]).expand(B, -1)[:, None, :].expand_as(d)
        x, y = self.ref.to_xy(sq, d)
        dx, dy = x[..., 1:] - x[..., :-1], y[..., 1:] - y[..., :-1]
        seg = torch.hypot(dx, dy).clamp(min=1e-6)
        yaw_seg = torch.atan2(dy, dx)
        yaw = torch.cat([yaw_seg[..., :1], yaw_seg], -1)
        arc = torch.cat([torch.zeros_like(seg[..., :1]), seg.cumsum(-1)], -1)
        dyaw = (yaw_seg[..., 1:] - yaw_seg[..., :-1] + math.pi) % (2 * math.pi) - math.pi
        km = dyaw / (0.5 * (seg[..., 1:] + seg[..., :-1]))
        kappa = torch.cat([km[..., :1], km, km[..., -1:]], -1)
        return {"x": x, "y": y, "yaw": yaw, "kappa": kappa, "arc": arc, "d": d, "d_target": dT, "length": L}

    @staticmethod
    def _speed(kappa, arc, v0, v_max, a_up, a_down, a_lat):
        cap = torch.clamp(torch.sqrt(a_lat / kappa.abs().clamp(min=1e-6)), max=v_max)
        ds = arc[..., 1:] - arc[..., :-1]
        K = cap.shape[-1]
        lim = [None] * K
        lim[K - 1] = cap[..., K - 1]
        for k in range(K - 2, -1, -1):
            lim[k] = torch.minimum(cap[..., k], torch.sqrt(lim[k + 1] ** 2 + 2.0 * a_down * ds[..., k]))
        limit = torch.stack(lim, -1)
        vs = [v0[:, None].expand_as(cap[..., 0])]
        for k in range(1, K):
            vs.append(torch.minimum(limit[..., k], torch.sqrt(vs[-1] ** 2 + 2.0 * a_up * ds[..., k - 1])))
        v = torch.stack(vs, -1)
        vm = (0.5 * (v[..., 1:] + v[..., :-1])).clamp(min=0.3)
        t = torch.cat([torch.zeros_like(v[..., :1]), (ds / vm).cumsum(-1)], -1)
        return limit, v, t

    # ---------------------------------------------------------------- collision
    def _check(self, px, py, pyaw, t, rows, mask, hl, hw, clearance, horizon_s, per_object=False, chunk=256):
        """check_paths for every env: paths (B, N, K), t (B, N, K), rows (B, M, 15) with mask (B, M).
        -> first_hit (B, N) long (-1 none), near_time (B, N); per_object: first hit per (B, N, M) instead
        (no near time). Only the masked objects are predicted, each against its own env's paths."""
        B, N, K = px.shape
        M = rows.shape[1]
        BIG = K + 1
        fh_flat = torch.full((B * N * (M if per_object else 1),), BIG, dtype=torch.long, device=self.dev)
        close_g = torch.zeros((B, N, K), dtype=torch.bool, device=self.dev)
        ob, om = torch.nonzero(mask, as_tuple=True)
        r_ego = math.hypot(hl, hw + clearance)
        for c0 in range(0, len(ob), chunk):
            b, m = ob[c0:c0 + chunk], om[c0:c0 + chunk]
            R = rows[b, m]                                                        # (P, 15)
            tc = t[b].clamp(max=horizon_s)                                        # (P, N, K)
            ox = R[:, 0, None, None] + R[:, 3, None, None] * tc
            oy = R[:, 1, None, None] + R[:, 4, None, None] * tc
            oyaw = R[:, 2, None, None].expand_as(ox)
            road = R[:, 10] > 0.5
            if bool(road.any()):
                rb = torch.nonzero(road, as_tuple=True)[0]
                bb = b[rb]
                s = R[rb, 7, None, None] + R[rb, 11, None, None] * tc[rb]
                dd = R[rb, 8, None, None] + R[rb, 12, None, None] * tc[rb]
                L = self.ref.length[bb][:, None, None]
                sc = torch.minimum(s.clamp(min=0.0), L)
                xs = self.ref.s[bb]
                q = sc.reshape(len(rb), -1)
                ii = torch.searchsorted(xs, q.contiguous()).clamp(1, xs.shape[1] - 1)
                x0, x1 = xs.gather(1, ii - 1), xs.gather(1, ii)
                w = ((q - x0) / (x1 - x0).clamp(min=1e-12)).clamp(0.0, 1.0)
                lerp = lambda a: (a.gather(1, ii - 1) + w * (a.gather(1, ii) - a.gather(1, ii - 1))).reshape(sc.shape)  # noqa: E731
                rx, ry, rth = lerp(self.ref.x[bb]), lerp(self.ref.y[bb]), lerp(self.ref.th[bb])
                over = (s - L).clamp(min=0.0) + s.clamp(max=0.0)
                ox[rb] = rx + over * torch.cos(rth) - dd * torch.sin(rth)
                oy[rb] = ry + over * torch.sin(rth) + dd * torch.cos(rth)
                oyaw = oyaw.clone()
                oyaw[rb] = rth + R[rb, 13, None, None]
            r_obs = 0.5 * torch.hypot(R[:, 5], R[:, 6])[:, None, None]
            ex, ey = px[b], py[b]
            near = torch.hypot(ex - ox, ey - oy) < (r_ego + r_obs)
            near[:, :, 0] = False
            pi, ni, ki = torch.nonzero(near, as_tuple=True)
            if len(pi) == 0:
                continue
            bi = b[pi]
            yaw = pyaw[bi, ni, ki]
            obox = corners(ox[pi, ni, ki], oy[pi, ni, ki], oyaw[pi, ni, ki], 0.5 * R[pi, 5], 0.5 * R[pi, 6])
            exs, eys = px[bi, ni, ki], py[bi, ni, ki]
            hit = sat(corners(exs, eys, yaw, hl, hw), obox)
            key = (bi * N + ni) * (M if per_object else 1) + (m[pi] if per_object else 0)
            fh_flat.scatter_reduce_(0, key[hit], ki[hit], reduce="amin")
            if not per_object and clearance > 0:
                close = sat(corners(exs, eys, yaw, hl, hw + clearance), obox)
                close_g[bi[close], ni[close], ki[close]] = True
        fh = fh_flat.view(B, N, M) if per_object else fh_flat.view(B, N)
        fh = torch.where(fh >= BIG, torch.full_like(fh, -1), fh)
        if per_object:
            return fh, None
        limit = torch.where(fh >= 0, fh, torch.full_like(fh, K))[..., None]
        before = torch.arange(K, device=self.dev)[None, None] < limit
        dt = t[..., 1:] - t[..., :-1]
        near_time = ((close_g & before)[..., 1:].to(F) * dt).sum(-1)
        return fh, near_time

    # ---------------------------------------------------------------- objects
    def _classify(self, s0, obj, valid, now):
        """obj (B, M, 9) [id, x, y, yaw, vx, vy, length, width, class] -> rows (B, M, 15) + masks."""
        p = self.p
        x, y, yaw, vx, vy, L, W, cls = (obj[..., i] for i in range(1, 9))
        ped = torch.round(cls) == p.ped_class
        speed = torch.hypot(vx, vy)
        idx = obj[..., 0].long().clamp(0, self.M - 1)
        moving = valid & (speed >= p.v_moving)
        lm = self.last_moving.gather(1, idx)
        lm = torch.where(moving, now[:, None].expand_as(lm), lm)
        self.last_moving.scatter_(1, idx, torch.where(valid, lm, self.last_moving.gather(1, idx)))
        s_o, d_o = self.ref.project(x, y)
        _, _, theta, kap = self.ref.at(s_o)
        heading = torch.where(speed >= 0.3, torch.atan2(vy, vx), yaw)
        rel = wrap(heading - theta)
        same_dir = torch.cos(rel) > math.cos(math.radians(45.0))
        on_road = (p.road_prediction & ~ped & (speed >= 0.3) & (d_o.abs() <= p.road_max_d)
                   & (torch.cos(rel).abs() > math.cos(math.radians(p.road_angle_deg)))
                   & (s_o > 0.0) & (s_o < self.ref.length[:, None]))
        rows = torch.stack([x, y, yaw, vx, vy, L, W, s_o, d_o, speed * torch.cos(rel), on_road.to(F),
                            speed * torch.cos(rel) / (1.0 - kap * d_o).clamp(min=0.5), speed * torch.sin(rel),
                            wrap(yaw - theta), ped.to(F)], -1)
        recent = (now[:, None] - lm) < p.stopped_static_s
        sd = valid & same_dir & recent & ~ped
        e = s0[:, None]
        follow = sd & (s_o >= e)
        along = sd & ~follow & (s_o > e - 0.5 * (p.ego_length + L) - p.alongside_m)
        rear = sd & ~follow & ~along
        avoid = valid & ~follow & ~rear
        return rows, avoid, follow, rear

    # ---------------------------------------------------------------- one cycle for all envs
    @torch.no_grad()
    def plan(self, ego, obj, valid, now, env_chunk=128):
        """plan() in env chunks (memory: the lattice of 512 envs x 63 paths x 89 points is ~3 GB in float64)."""
        B = ego.shape[0]
        if B <= env_chunk:
            return self._plan(ego, obj, valid, now)
        full = (self.B, self.ref, self.prev_target, self.prev_accel, self.prev_time, self.last_moving)
        outs = []
        for c0 in range(0, B, env_chunk):
            sl = slice(c0, c0 + env_chunk)
            sub = Ref.__new__(Ref)
            for k_ in ("s", "x", "y", "th", "k", "n", "length"):
                setattr(sub, k_, getattr(full[1], k_)[sl])
            self.B, self.ref = sl.stop - c0 if sl.stop <= B else B - c0, sub
            self.prev_target, self.prev_accel = full[2][sl].clone(), full[3][sl].clone()
            self.prev_time, self.last_moving = full[4][sl].clone(), full[5][sl].clone()
            self.B = self.prev_target.shape[0]
            outs.append(self._plan(ego[sl], obj[sl], valid[sl], now[sl]))
            full[2][sl], full[3][sl], full[4][sl], full[5][sl] = self.prev_target, self.prev_accel, self.prev_time, self.last_moving
        self.B, self.ref, self.prev_target, self.prev_accel, self.prev_time, self.last_moving = full
        return tuple(torch.cat([o[i] for o in outs]) for i in range(3))

    def _plan(self, ego, obj, valid, now):
        """ego (B, 4) map frame x, y, yaw, v; obj (B, M, 9); valid (B, M); now (B,).
        -> accel (B,), curvature (B,) [map frame], stop_request (B,) bool."""
        p, B = self.p, self.B
        ego, obj, now = ego.to(F), obj.to(F), now.to(F)
        x, y, yaw, v = ego.unbind(-1)
        s0, d0 = (z[:, 0] for z in self.ref.project(x[:, None], y[:, None]))
        off = d0.abs() > p.off_route_m
        _, _, th0, k0 = self.ref.at(s0)
        dd0 = ((1.0 - k0 * d0) * torch.tan(wrap(yaw - th0))).clamp(-1.0, 1.0)
        P = self._paths(s0, d0, dd0, v)
        N, K = P["x"].shape[1:]
        vlimit, _, t = self._speed(P["kappa"], P["arc"], v, p.v_nom, p.a_up, p.a_brake, p.a_lat)
        ok = P["kappa"].abs().amax(-1) <= p.kappa_max
        cor = corners(P["x"], P["y"], P["yaw"], 0.5 * p.ego_length, 0.5 * p.ego_width)           # (B, N, K, 4, 2)
        pts = torch.cat([cor, 0.5 * (cor + torch.roll(cor, -1, dims=3))], 3)
        ok &= self._contains(cor[..., 0], cor[..., 1]).all(-1).all(-1)
        dist = self._clearance(pts[..., 0], pts[..., 1]).amin(-1)                                  # (B, N, K)
        need = torch.clamp(dist[:, 0, 0] - 0.05, min=0.0).clamp(max=p.edge_hard)
        ok &= dist[..., 1:].amin(-1) >= need[:, None]
        dt_k = torch.minimum(t, torch.tensor(p.horizon_s, dtype=F, device=self.dev))
        dt_k = dt_k[..., 1:] - dt_k[..., :-1]
        edge_cost = p.w_edge * ((p.edge_soft - dist[..., 1:]).clamp(min=0.0) ** 2 * dt_k).sum(-1)
        # objects in range
        dx, dy = obj[..., 1] - x[:, None], obj[..., 2] - y[:, None]
        fwd = dx * torch.cos(yaw)[:, None] + dy * torch.sin(yaw)[:, None]
        left = -dx * torch.sin(yaw)[:, None] + dy * torch.cos(yaw)[:, None]
        ell = torch.where(fwd > 0.0, fwd / p.object_range_front_scale, fwd) ** 2 + left ** 2
        valid = valid & (ell <= p.object_range ** 2) & (fwd ** 2 + left ** 2 <= p.object_range_max ** 2)
        rows, avoid, follow, rear = self._classify(s0, obj, valid, now)
        # pedestrians on the road ahead
        ped = avoid & (rows[..., 14] > 0.5)
        front = 0.5 * p.ego_length
        gap = rows[..., 7] - s0[:, None] - front
        ahead = ped & (gap > -p.ped_radius) & (rows[..., 7] - s0[:, None] <= p.ped_range)
        ahead &= self._contains(rows[..., 0], rows[..., 1])
        lat = (rows[..., 8] - d0[:, None]).abs() - (0.5 * p.ego_width + p.ped_corridor)
        toward = -torch.sign(rows[..., 8] - d0[:, None]) * rows[..., 12]
        away = toward < -0.3
        toward = torch.where(away, toward, toward.clamp(min=p.ped_start_speed))
        t_in = torch.where(lat <= 0.0, torch.zeros_like(lat),
                           torch.where(toward > 0.1, lat / toward.clamp(min=0.1), torch.full_like(lat, INF)))
        t_clear = (rows[..., 7] - s0[:, None] + front + p.ped_radius) / v.clamp(min=0.1)[:, None]
        conflict = t_in < t_clear + p.ped_clear_margin_s
        committed = ((v * v / (2.0 * p.ped_commit_decel))[:, None] > gap - p.ped_radius) & (t_in > 0.0)
        peds_on = ahead & conflict & ~committed
        has_ped = peds_on.any(-1)
        hl, hw = 0.5 * p.ego_length + p.margin_lon, 0.5 * p.ego_width + p.margin_lat
        first_hit, near_time = self._check(P["x"], P["y"], P["yaw"], t, rows, avoid, hl, hw, p.clearance, p.horizon_s)
        # merge threats (rear_merge): moving rear vehicles outside the ego's corridor, moved ahead
        spd = torch.hypot(rows[..., 3], rows[..., 4])
        mrg = rear & (spd >= p.v_moving) & ((rows[..., 8] - d0[:, None]).abs() >= 0.5 * (p.ego_width + rows[..., 6])) \
            if p.rear_merge else torch.zeros_like(rear)
        mrows = rows.clone()
        lead_m = p.rear_headway_s * spd + p.rear_gap
        sp = spd.clamp(min=1e-9)
        mrows[..., 0] += rows[..., 3] / sp * lead_m
        mrows[..., 1] += rows[..., 4] / sp * lead_m
        mrows[..., 7] += lead_m * torch.sign(rows[..., 9])
        now_gap = (d0[:, None] - mrows[..., 8]).abs()                                           # (B, M)
        closest = (P["d"][..., None] - mrows[:, None, None, :, 8]).abs().amin(2)                # (B, N, M)
        merge_mask = (closest < now_gap[:, None, :] - p.rear_merge_dd) & mrg[:, None, :]
        def nonneg_min(a, b):                         # min over the hits, -1 = none (the sequential loop's result)
            both = (a >= 0) & (b >= 0)
            return torch.where(both, torch.minimum(a, b), torch.maximum(a, b))
        if bool(mrg.any()):
            hm, _ = self._check(P["x"], P["y"], P["yaw"], t, mrows, mrg, hl, hw, 0.0, p.horizon_s, per_object=True)
            hm = torch.where(merge_mask & (hm >= 0), hm, torch.full_like(hm, 10 ** 9)).amin(-1)
            first_hit = nonneg_min(first_hit, torch.where(hm < 10 ** 9, hm, torch.full_like(hm, -1)))
        arc_at = P["arc"].gather(2, first_hit.clamp(min=0)[..., None])[..., 0]
        free = torch.where(first_hit >= 0, arc_at, torch.full_like(arc_at, INF))
        vv = v.clamp(min=2.0)[:, None]
        cost = (p.w_offset * P["d_target"] ** 2 + p.w_switch * (P["d_target"] - self.prev_target[:, None]) ** 2
                + p.w_length / (P["length"] / vv) + p.w_close * near_time + edge_cost)
        clear = ok & torch.isinf(free)
        squeeze = torch.zeros(B, dtype=torch.bool, device=self.dev)
        try_sq = ~clear.any(-1) & ok.any(-1)
        if p.margin_lat_tight < p.margin_lat and bool(try_sq.any()):
            hwt = 0.5 * p.ego_width + p.margin_lat_tight
            ht, _ = self._check(P["x"], P["y"], P["yaw"], t, rows, avoid & try_sq[:, None], hl, hwt, p.clearance, p.horizon_s)
            if bool((mrg & try_sq[:, None]).any()):
                hm, _ = self._check(P["x"], P["y"], P["yaw"], t, mrows, mrg & try_sq[:, None], hl, hwt, 0.0,
                                    p.horizon_s, per_object=True)
                hm = torch.where(merge_mask & (hm >= 0), hm, torch.full_like(hm, 10 ** 9)).amin(-1)
                ht = nonneg_min(ht, torch.where(hm < 10 ** 9, hm, torch.full_like(hm, -1)))
            clear_t = ok & (ht < 0)
            sq = try_sq & clear_t.any(-1)
            squeeze = sq
            clear = torch.where(sq[:, None], clear_t, clear)
            free = torch.where(sq[:, None] & clear_t, torch.full_like(free, INF), free)
        keep = ok & ~merge_mask.any(-1)
        pool = torch.where(keep.any(-1)[:, None], keep, ok)
        big = torch.full_like(cost, INF)
        i_clear = torch.where(clear, cost, big).argmin(-1)
        i_pool = torch.where(pool, cost, big).argmin(-1)
        i_inf = (P["d_target"].abs() + 1e-3 * cost).argmin(-1)
        has_clear, has_ok = clear.any(-1), ok.any(-1)
        i = torch.where(has_clear, i_clear, torch.where(has_ok, i_pool, i_inf))
        state = torch.where(has_clear, torch.where(squeeze, 1, 0), torch.where(has_ok, 2, 3))   # clear sq blocked infeas
        mode = torch.zeros(B, dtype=torch.long, device=self.dev)                                 # 0 cruise 1 escape 2 evade
        mode_lim = vlimit
        evade_free = torch.full((B,), INF, dtype=F, device=self.dev)
        movers_m = spd >= p.v_moving
        both_mask = avoid | follow | rear
        # ---- blocked: stop on the path whose stop is hit latest; escape / evade if the stop is hit
        blk = (state == 2) & p.escape & ~has_ped
        if bool(blk.any()):
            mv = (avoid | rear) & movers_m & blk[:, None]
            s_stop = free - p.standoff
            tj = self._stop_hit(P, v, rows, mv, s_stop)                                         # (B, N)
            order_cost = torch.where(pool, cost, big)
            inf_ok = pool & torch.isinf(tj)
            # first in cost order with inf stop-hit time, else the latest (first among equals in cost order)
            i_inf_first = torch.where(inf_ok, order_cost, big).argmin(-1)
            tj_pool = torch.where(pool, tj, torch.full_like(tj, -INF))
            best_t = tj_pool.amax(-1)
            cand = pool & (tj_pool == best_t[:, None])
            i_late = torch.where(cand, order_cost, big).argmin(-1)
            i_stop = torch.where(inf_ok.any(-1), i_inf_first, i_late)
            t_stop = torch.where(inf_ok.any(-1), torch.full_like(best_t, INF), best_t)
            i = torch.where(blk, i_stop, i)
            walk = mv & (rows[..., 14] > 0.5)
            tw = self._stop_hit(P, v, rows, walk, s_stop, only=i)
            stop_hit = blk & torch.isfinite(t_stop)
            ped_hit = stop_hit & torch.isfinite(tw)
            state = torch.where(ped_hit, 4, state)                                              # blocked_stop_hit
            esc = stop_hit & ~ped_hit
            if bool(esc.any()):
                vlim_e, _, t_e = self._speed(P["kappa"], P["arc"], v, p.v_escape, p.a_escape, p.a_brake, p.a_lat)
                bm = both_mask & esc[:, None]
                hit_e, near_e = self._check(P["x"], P["y"], P["yaw"], t_e, rows, bm, hl, hw, p.clearance, p.horizon_s)
                clear_e = ok & (hit_e < 0)
                cost_e = cost - p.w_close * near_time + p.w_close * near_e
                ce = esc & clear_e.any(-1)
                i = torch.where(ce, torch.where(clear_e, cost_e, big).argmin(-1), i)
                state = torch.where(ce, 5, state)                                               # escape
                mode = torch.where(ce, 1, mode)
                mode_lim = torch.where(ce[:, None, None], vlim_e, mode_lim)
                ev = esc & ~clear_e.any(-1)
                if bool(ev.any()):
                    mm = both_mask & movers_m & ev[:, None]
                    hn, _ = self._check(P["x"], P["y"], P["yaw"], t, rows, mm, hl, hw, p.clearance, p.horizon_s)
                    he, _ = self._check(P["x"], P["y"], P["yaw"], t_e, rows, mm, hl, hw, p.clearance, p.horizon_s)
                    thn = torch.where(hn >= 0, t.gather(2, hn.clamp(min=0)[..., None])[..., 0], big)
                    the = torch.where(he >= 0, t_e.gather(2, he.clamp(min=0)[..., None])[..., 0], big)
                    th = torch.where(ok, torch.maximum(thn, the), torch.full_like(thn, -INF))
                    j = (th.clamp(max=1e6) - 1e-3 * cost).argmax(-1)
                    thj = th.gather(1, j[:, None])[:, 0]
                    go = ev & (thj >= t_stop + p.evade_margin)
                    i = torch.where(go, j, i)
                    state = torch.where(go, 6, torch.where(ev, 4, state))                       # evade / stop hit
                    esc_mode = the.gather(1, j[:, None])[:, 0] > thn.gather(1, j[:, None])[:, 0]
                    mode = torch.where(go, torch.where(esc_mode, 1, 2), mode)
                    mode_lim = torch.where((go & esc_mode)[:, None, None], vlim_e, mode_lim)
                    if bool(go.any()):
                        st = both_mask & ~movers_m & go[:, None]
                        sel = lambda a: a.gather(1, i[:, None, None].expand(-1, 1, K))  # noqa: E731
                        hs, _ = self._check(sel(P["x"]), sel(P["y"]), sel(P["yaw"]), sel(t), rows, st, hl, hw,
                                            p.clearance, p.horizon_s)
                        ef = torch.where(hs[:, 0] >= 0, sel(P["arc"])[:, 0].gather(1, hs.clamp(min=0))[:, 0],
                                         torch.full_like(evade_free, INF))
                        evade_free = torch.where(go, ef, evade_free)
        # ---- rear threat while clear / squeeze
        rt = (state <= 1) & p.escape & p.rear_threat & ~has_ped & (rear & movers_m).any(-1)
        if bool(rt.any()):
            sel = lambda a: a.gather(1, i[:, None, None].expand(-1, 1, K))  # noqa: E731
            hr, _ = self._check(sel(P["x"]), sel(P["y"]), sel(P["yaw"]), sel(t), rows, rear & movers_m & rt[:, None],
                                hl, hw, p.clearance, p.horizon_s)
            t_hr = sel(t)[:, 0].gather(1, hr.clamp(min=0))[:, 0]
            thr = rt & (hr[:, 0] >= 0) & (t_hr <= p.rear_ttc)
            if bool(thr.any()):
                vlim_e, _, t_e = self._speed(P["kappa"], P["arc"], v, p.v_escape, p.a_escape, p.a_brake, p.a_lat)
                hit_e, near_e = self._check(P["x"], P["y"], P["yaw"], t_e, rows, both_mask & thr[:, None], hl, hw,
                                            p.clearance, p.horizon_s)
                clear_e = ok & (hit_e < 0)
                cost_e = cost - p.w_close * near_time + p.w_close * near_e
                ce = thr & clear_e.any(-1)
                i = torch.where(ce, torch.where(clear_e, cost_e, big).argmin(-1), i)
                state = torch.where(ce, 5, state)
                mode = torch.where(ce, 1, mode)
                mode_lim = torch.where(ce[:, None, None], vlim_e, mode_lim)
        self.prev_target = torch.where(off, self.prev_target, P["d_target"].gather(1, i[:, None])[:, 0])
        # ---- longitudinal
        g1 = lambda a: a.gather(1, i[:, None, None].expand(-1, 1, a.shape[-1]))[:, 0]  # noqa: E731
        arc_i, d_i = g1(P["arc"]), g1(P["d"])
        preview = v * p.tau
        lim_i = g1(mode_lim)
        vl = interp(preview[:, None], arc_i, lim_i)[:, 0]
        fast = mode == 1
        vt_m = torch.minimum(torch.where(fast, p.v_escape, p.v_nom), vl)
        vt_m = torch.where(torch.isfinite(evade_free),
                           torch.minimum(vt_m, torch.sqrt(2.0 * p.a_brake * (evade_free - p.standoff - preview).clamp(min=0.0))), vt_m)
        a_hi_m = torch.where(fast, p.a_escape, p.a_up)
        acc_m = ((vt_m - v) / torch.where(fast, p.tau_escape, p.tau)).clamp(min=p.a_min)
        acc_m = torch.minimum(acc_m, torch.where(v >= p.v_start, a_hi_m, torch.full_like(v, p.a_start)))
        vt = torch.minimum(torch.where(squeeze, p.v_squeeze, p.v_nom), interp(preview[:, None], arc_i, g1(vlimit))[:, 0])
        free_i = free.gather(1, i[:, None])[:, 0]
        s_stop = torch.where(torch.isfinite(free_i), free_i - p.standoff, torch.full_like(free_i, INF))
        end_s = self.ref.length - s0
        s_stop = torch.minimum(s_stop, end_s - 0.5)
        v_stop = torch.sqrt(2.0 * p.a_brake * (s_stop - preview).clamp(min=0.0))
        vt = torch.where(torch.isfinite(s_stop) & (v_stop < vt), v_stop, vt)
        if bool(has_ped.any()):
            vt = torch.where(has_ped, torch.minimum(vt, torch.full_like(vt, p.v_ped)), vt)
            s_ped = torch.where(peds_on, rows[..., 7] - s0[:, None], torch.full_like(rows[..., 7], INF)).amin(-1) \
                - p.ped_standoff - 0.5 * p.ego_length
            v_ps = torch.sqrt(2.0 * p.a_brake * (s_ped - preview).clamp(min=0.0))
            vt = torch.where(has_ped, torch.minimum(vt, v_ps), vt)
        # lead: nearest followed vehicle in the selected path's corridor
        d_here = interp(rows[..., 7] - s0[:, None], self.s_rel[None].expand(B, -1).contiguous(), d_i)
        inside = follow & ((rows[..., 8] - d_here).abs() <= 0.5 * (p.ego_width + rows[..., 6]) + 0.3)
        lgap = torch.where(inside, rows[..., 7] - s0[:, None] - 0.5 * (p.ego_length + rows[..., 5]),
                           torch.full_like(rows[..., 7], INF))
        jl = lgap.argmin(-1)
        has_lead = inside.any(-1)
        gap_l = lgap.gather(1, jl[:, None])[:, 0]
        v_lead = rows[..., 9].gather(1, jl[:, None])[:, 0].clamp(min=0.0)
        margin = gap_l - p.follow_gap - p.follow_headway * v - (v - v_lead).clamp(min=0.0) * p.tau
        v_follow = torch.sqrt((v_lead ** 2 + 2.0 * p.a_brake * margin).clamp(min=0.0))
        vt = torch.where(has_lead, torch.minimum(vt, v_follow), vt)
        acc_c = ((vt - v) / p.tau).clamp(min=p.a_min)
        acc_c = torch.minimum(acc_c, torch.where(v >= p.v_start, torch.full_like(v, p.a_up), torch.full_like(v, p.a_start)))
        accel = torch.where(mode > 0, acc_m, acc_c)
        jerk = torch.where(mode == 1, p.jerk_escape, p.jerk_up)
        dtp = torch.where(torch.isnan(self.prev_time), torch.full_like(now, 0.2), now - self.prev_time)
        accel = torch.minimum(accel, self.prev_accel + jerk * dtp.clamp(min=0.0))
        self.prev_accel = torch.where(off, self.prev_accel, accel)
        self.prev_time = torch.where(off, self.prev_time, now)
        kappa = self._track(g1(P["x"]), g1(P["y"]), g1(P["kappa"]), x, y, yaw, v)
        accel = torch.where(off, torch.zeros_like(accel), accel)
        kappa = torch.where(off, torch.zeros_like(kappa), kappa)
        self.state = state
        return accel, kappa, off

    def _stop_hit(self, P, v, rows, mask, s_stop, only=None, dt=0.2):
        """_stop_hit_time for every candidate (B, N) (or the selected one, only=(B,) index -> (B,))."""
        p = self.p
        B = v.shape[0]
        tt = torch.arange(0.0, p.horizon_s + 1e-9, dt, dtype=F, device=self.dev)               # (T,)
        if only is not None:
            sel = lambda a: a.gather(1, only[:, None, None].expand(-1, 1, a.shape[-1]))  # noqa: E731
            arc, X, Y, YW = sel(P["arc"]), sel(P["x"]), sel(P["y"]), sel(P["yaw"])
            s_stop = s_stop.gather(1, only[:, None])
        else:
            arc, X, Y, YW = P["arc"], P["x"], P["y"], P["yaw"]
        n = arc.shape[1]
        a = torch.minimum(torch.full_like(s_stop, p.a_stop_check),
                          (v[:, None] ** 2 / (2.0 * s_stop.clamp(min=0.1))).clamp(min=0.3))
        a = torch.where(torch.isfinite(s_stop), a, torch.full_like(a, 0.3))   # inf free: a = max(0, 0.3)
        vv = v[:, None, None]
        tq = tt[None, None]
        s = torch.where(tq < vv / a[..., None], vv * tq - 0.5 * a[..., None] * tq ** 2, 0.5 * vv * vv / a[..., None])
        flat = lambda z: z.reshape(B * n, -1)  # noqa: E731
        yaw_u = YW.clone()
        dyw = torch.diff(yaw_u, dim=-1)
        yaw_u = torch.cat([yaw_u[..., :1], yaw_u[..., :1] + torch.cumsum(dyw - 2 * math.pi * torch.round(dyw / (2 * math.pi)), -1)], -1)
        px = interp(flat(s), flat(arc), flat(X)).reshape(B, n, -1)
        py = interp(flat(s), flat(arc), flat(Y)).reshape(B, n, -1)
        pyw = interp(flat(s), flat(arc), flat(yaw_u)).reshape(B, n, -1)
        t3 = tt[None, None].expand(B, n, -1).contiguous()
        hit, _ = self._check(px, py, pyw, t3, rows, mask, 0.5 * p.ego_length + p.margin_lon,
                             0.5 * p.ego_width + p.margin_lat, p.clearance, p.horizon_s)
        th = torch.where(hit >= 0, tt[hit.clamp(min=0)], torch.full_like(hit, INF, dtype=F))
        return th[:, 0] if only is not None else th

    def _track(self, X, Y, Kp, x, y, yaw, v):
        """tracking.track curvature on the selected path (B, K) from the pose."""
        d = torch.hypot(X - x[:, None], Y - y[:, None])
        i = d.argmin(-1)
        c, s = torch.cos(yaw), torch.sin(yaw)
        seg = torch.hypot(X[:, 1:] - X[:, :-1], Y[:, 1:] - Y[:, :-1])
        sarc = torch.cat([torch.zeros_like(seg[:, :1]), seg.cumsum(-1)], -1)
        ld = (3.0 + 0.6 * v.clamp(min=0.0)).clamp(max=12.0)
        s_t = sarc.gather(1, i[:, None])[:, 0] + ld
        tx = interp(s_t[:, None], sarc, X)[:, 0]
        ty = interp(s_t[:, None], sarc, Y)[:, 0]
        dx_, dy_ = X[:, -1] - X[:, -2], Y[:, -1] - Y[:, -2]
        nn = torch.hypot(dx_, dy_)
        ux = torch.where(nn > 1e-6, dx_ / nn.clamp(min=1e-12), torch.cos(yaw))
        uy = torch.where(nn > 1e-6, dy_ / nn.clamp(min=1e-12), torch.sin(yaw))
        past = s_t > sarc[:, -1]
        tx = torch.where(past, X[:, -1] + ux * (s_t - sarc[:, -1]), tx)
        ty = torch.where(past, Y[:, -1] + uy * (s_t - sarc[:, -1]), ty)
        lx, ly = c * (tx - x) + s * (ty - y), -s * (tx - x) + c * (ty - y)
        d2 = lx * lx + ly * ly
        k = torch.where(d2 < 0.25, Kp.gather(1, i[:, None])[:, 0], 2.0 * ly / d2.clamp(min=1e-12))
        return k.clamp(-0.46, 0.46)
