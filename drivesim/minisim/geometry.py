"""Boxes, angles, polylines.

Everything here is batched: the leading dimensions are free, the last dimension is the one the
function names. The simulator steps thousands of scenarios at once, so no function in this module
may loop over scenarios.
"""
import math

import numpy as np
import torch

TWO_PI = 2.0 * math.pi


def wrap_angle(a):
    """Map an angle to (-pi, pi]. Works for tensors and arrays."""
    if isinstance(a, torch.Tensor):
        return a - TWO_PI * torch.floor((a + math.pi) / TWO_PI)
    return a - TWO_PI * np.floor((a + math.pi) / TWO_PI)


def box_corners(cx, cy, yaw, length, width):
    """Corners of an oriented box, shape (..., 4, 2).

    Order: front-left, front-right, rear-right, rear-left. The first corner pair is the front
    bumper, which the at-fault judge needs.
    """
    cx, cy, yaw, length, width = torch.broadcast_tensors(
        *[torch.as_tensor(v, dtype=torch.float32) for v in (cx, cy, yaw, length, width)])
    c, s = torch.cos(yaw), torch.sin(yaw)
    hl, hw = length / 2, width / 2
    px = torch.stack([hl, hl, -hl, -hl], -1)
    py = torch.stack([hw, -hw, -hw, hw], -1)
    x = cx[..., None] + c[..., None] * px - s[..., None] * py
    y = cy[..., None] + s[..., None] * px + c[..., None] * py
    return torch.stack([x, y], -1)


def _proj_radius(yaw, length, width, nx, ny):
    """Half-width of a box's projection onto the unit axis (nx, ny)."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    return (length / 2) * (c * nx + s * ny).abs() + (width / 2) * (-s * nx + c * ny).abs()


def obb_overlap(ax, ay, ayaw, al, aw, bx, by, byaw, bl, bw):
    """Separating-axis test for two oriented boxes. Returns a bool tensor of the broadcast shape.

    Four candidate axes, two per box. The boxes are disjoint as soon as one axis separates them.
    """
    dx, dy = bx - ax, by - ay
    sep = None
    for yaw in (ayaw, byaw):
        c, s = torch.cos(yaw), torch.sin(yaw)
        for nx, ny in ((c, s), (-s, c)):
            gap = (dx * nx + dy * ny).abs() - (_proj_radius(ayaw, al, aw, nx, ny)
                                               + _proj_radius(byaw, bl, bw, nx, ny))
            sep = gap > 0 if sep is None else (sep | (gap > 0))
    return ~sep


# ----------------------------------------------------------------------------- polylines (numpy)
def polyline_arclength(xy):
    """Cumulative arclength of a polyline, shape (N,)."""
    d = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def resample_polyline(xy, ds):
    """Resample a polyline to uniform arclength spacing ``ds``.

    Uniform spacing is what makes a route lookup O(1): the point at arclength s is sample s/ds.
    """
    s = polyline_arclength(xy)
    n = max(2, int(math.floor(s[-1] / ds)) + 1)
    sq = np.arange(n) * ds
    return np.stack([np.interp(sq, s, xy[:, 0]), np.interp(sq, s, xy[:, 1])], 1)


def polyline_frame(xy, ds):
    """Heading and signed curvature at every sample of a uniformly spaced polyline."""
    d = np.gradient(xy, ds, axis=0)
    yaw = np.arctan2(d[:, 1], d[:, 0])
    dyaw = wrap_angle(np.diff(yaw))
    curv = np.concatenate([dyaw, dyaw[-1:]]) / ds
    # a little smoothing: the generator's piecewise-constant curvature is otherwise spiky
    k = np.ones(5) / 5.0
    curv = np.convolve(curv, k, mode="same")
    return yaw.astype(np.float32), curv.astype(np.float32)


# ----------------------------------------------------------------------------- route lookup (torch)
def project_to_route(route, route_len, sc, x, y, ds, s_hint=None, window=16):
    """Nearest point on each scenario's route: returns (s, lateral offset, route heading).

    ``route`` is the whole bank's (S, R, 2) tensor and ``sc`` picks one route per environment, so
    nothing of size (envs, R) is ever materialised. ``lateral`` is signed, positive to the left.
    With ``s_hint`` only a window of the route is searched, which is what the stepping loop uses --
    the car moves at most 3 m in a step. Without it the whole route is searched, as a reset needs.
    """
    R = route.shape[1]
    lens = route_len[sc]
    if s_hint is None:
        idx = torch.arange(R, device=route.device).expand(x.shape[0], R)
    else:
        c = (s_hint / ds).round().long()
        idx = (c[:, None] + torch.arange(-window, window + 1, device=route.device)[None, :]).clamp(min=0)
    idx = idx.minimum((lens - 1)[:, None].long())
    scx = sc[:, None]
    px = route[scx, idx, 0]
    py = route[scx, idx, 1]
    d2 = (px - x[:, None]) ** 2 + (py - y[:, None]) ** 2
    i = torch.gather(idx, 1, d2.argmin(1, keepdim=True)).squeeze(1)

    # refine on whichever of the two neighbouring segments is nearer
    pick = lambda j: (route[sc, j, 0], route[sc, j, 1])
    ia = (i - 1).clamp(min=0)
    ib = i.minimum((lens - 1).long())
    ic = (i + 1).minimum((lens - 1).long())
    best_s = i.to(route.dtype) * ds
    best_lat = torch.zeros_like(best_s)
    best_yaw = torch.zeros_like(best_s)
    best_d2 = torch.full_like(best_s, float("inf"))
    for i0, i1 in ((ia, ib), (ib, ic)):
        ax, ay = pick(i0)
        bx, by = pick(i1)
        ex, ey = bx - ax, by - ay
        L2 = (ex * ex + ey * ey).clamp(min=1e-9)
        t = (((x - ax) * ex + (y - ay) * ey) / L2).clamp(0.0, 1.0)
        qx, qy = ax + t * ex, ay + t * ey
        d2q = (x - qx) ** 2 + (y - qy) ** 2
        take = d2q < best_d2
        yaw = torch.atan2(ey, ex)
        lat = -(x - qx) * torch.sin(yaw) + (y - qy) * torch.cos(yaw)
        best_d2 = torch.where(take, d2q, best_d2)
        best_s = torch.where(take, (i0.to(route.dtype) + t) * ds, best_s)
        best_lat = torch.where(take, lat, best_lat)
        best_yaw = torch.where(take, yaw, best_yaw)
    return best_s, best_lat, best_yaw
