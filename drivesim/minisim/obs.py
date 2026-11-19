"""The observation: one function that builds both the BC targets' inputs and the RL inputs.

Everything is expressed in the ego's frame, so the same situation in two places on the map looks
the same to the policy. The observation layout and dimensions are:

    speed                                                             1
    route: 12 points 2-50 m ahead, heading error, lateral offset,
           route curvature                                           27
    where the expert ended: position, remaining arclength             3
    16 nearest agents within 60 m, 13 numbers each                  208
    32 rays: distance to the drivable-area edge, up to 30 m           32
                                                                   ----
                                                                    271
"""
import math

import torch

from .geometry import wrap_angle

# per agent: dx, dy, cos dyaw, sin dyaw, vx, vy, length, width, 4 type flags, present
AGENT_FEATS = 13


def obs_dim(cfg):
    oc = cfg.obs
    return (1
            + (2 * len(oc.route_offsets) + 2 + 1)
            + 3
            + oc.num_agents * AGENT_FEATS
            + oc.num_rays)


# ----------------------------------------------------------------------------- raster lookup
def raster_at(bank, sc, px, py):
    """The packed raster byte at the world point (px, py) of scenario ``sc`` (0 outside the raster).
    ``sc`` broadcasts against the leading dimension of ``px``."""
    extra = (1,) * (px.dim() - 1)
    ox = bank.raster_origin[sc, 0].reshape(-1, *extra)
    oy = bank.raster_origin[sc, 1].reshape(-1, *extra)
    res = bank.raster_res[sc].reshape(-1, *extra)
    ridx = bank.raster_idx[sc]
    H = bank.raster_hw[ridx, 0].reshape(-1, *extra)
    W = bank.raster_hw[ridx, 1].reshape(-1, *extra)
    off = bank.raster_off[ridx].reshape(-1, *extra)
    ix = ((px - ox) / res).floor().long()
    iy = ((py - oy) / res).floor().long()
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    pix = bank.raster[off + iy.clamp(min=0).minimum(H - 1) * W + ix.clamp(min=0).minimum(W - 1)]
    return pix * ok


def drivable_at(bank, sc, px, py, tol=False, bit=None):
    """Is the world point (px, py) inside the drivable area of scenario ``sc``?

    With ``tol`` the one-pixel dilated mask is used, which is what the off-road judge tests. ``bit`` reads another
    raster bit instead (2: solid lane marking); outside the raster it is False.
    """
    pix = raster_at(bank, sc, px, py)
    return ((pix >> (bit if bit is not None else 1 if tol else 0)) & 1).bool()


def raycast(bank, sc, x, y, yaw, num_rays, ray_samples):
    """Distance from (x, y) to the drivable-area edge along ``num_rays`` rays, shape (B, num_rays).

    Ray k points at ``yaw + k * 2pi / num_rays - pi``: ray 0 looks backwards, and the rays sweep
    the full circle. Each ray is tested at the fixed distances ``ray_samples`` and reports the
    first one that is outside; a ray that is never blocked reports the last sample.
    """
    dev = bank.route.device
    samples = torch.as_tensor(ray_samples, dtype=torch.float32, device=dev)
    ang = (yaw[:, None] + torch.arange(num_rays, device=dev, dtype=torch.float32)
           * (2 * math.pi / num_rays) - math.pi)
    cx, cy = torch.cos(ang)[:, :, None], torch.sin(ang)[:, :, None]
    px = x[:, None, None] + samples[None, None, :] * cx
    py = y[:, None, None] + samples[None, None, :] * cy
    blocked = ~drivable_at(bank, sc, px, py)
    any_b = blocked.any(-1)
    first = blocked.to(torch.uint8).argmax(-1)
    return torch.where(any_b, samples[first], samples[-1])


# ----------------------------------------------------------------------------- route lookup
def _interp_idx(lens, s, ds):
    """Sample indices and weight for linear interpolation at arclength ``s`` (shape (B, K))."""
    smax = ((lens.to(s.dtype) - 1.0) * ds)[:, None]
    f = s.clamp(min=0.0).minimum(smax) / ds
    i0 = f.floor().long()
    i1 = (i0 + 1).minimum((lens - 1)[:, None].long())
    return i0, i1, (f - i0.to(s.dtype))


def _interp1(vals, sc, i0, i1, w):
    """Interpolate a (S, R) per-scenario quantity without materialising ``vals[sc]``."""
    scx = sc[:, None]
    return vals[scx, i0] * (1 - w) + vals[scx, i1] * w


def route_points(bank, sc, s):
    """Points on the route at arclengths ``s`` (shape (B, K)); returns x and y of that shape."""
    i0, i1, w = _interp_idx(bank.route_len[sc], s, bank.route_ds)
    return (_interp1(bank.route[..., 0], sc, i0, i1, w),
            _interp1(bank.route[..., 1], sc, i0, i1, w))


def route_frame(bank, sc, s):
    """Route heading and curvature at arclengths ``s`` (shape (B, K))."""
    i0, i1, w = _interp_idx(bank.route_len[sc], s, bank.route_ds)
    return (_interp1(bank.route_yaw, sc, i0, i1, w),
            _interp1(bank.route_curv, sc, i0, i1, w))


# ----------------------------------------------------------------------------- the observation
def build_obs(bank, sc, x, y, yaw, v, s, lat, t, cfg):
    """Assemble the observation for a batch of envs. Every input has shape (B,)."""
    oc = cfg.obs
    dev = bank.route.device
    B = x.shape[0]
    c, si = torch.cos(yaw), torch.sin(yaw)
    parts = [(v / oc.v_scale)[:, None]]

    # --- route: points ahead, in the ego frame
    offs = torch.as_tensor(oc.route_offsets, dtype=torch.float32, device=dev)
    sq = s[:, None] + offs[None, :]
    rx, ry = route_points(bank, sc, sq)
    dx, dy = rx - x[:, None], ry - y[:, None]
    ex = (dx * c[:, None] + dy * si[:, None]) / oc.pos_scale
    ey = (-dx * si[:, None] + dy * c[:, None]) / oc.pos_scale
    parts += [ex, ey]
    ryaw, rcurv = route_frame(bank, sc, s[:, None])
    parts += [wrap_angle(ryaw - yaw[:, None]) / math.pi,
              (lat / oc.lat_scale)[:, None],
              (rcurv / oc.curv_scale).clamp(-4.0, 4.0)]

    # --- where the expert ended
    s_end = bank.expert_s_end[sc]
    gx, gy = route_points(bank, sc, s_end[:, None])
    dx, dy = gx[:, 0] - x, gy[:, 0] - y
    parts += [((dx * c + dy * si) / oc.pos_scale)[:, None],
              ((-dx * si + dy * c) / oc.pos_scale)[:, None],
              ((s_end - s) / oc.pos_scale).clamp(-4.0, 4.0)[:, None]]

    # --- nearest agents
    A = bank.agents.shape[1]
    ar = torch.arange(A, device=dev)[None, :].expand(B, A)
    scx = sc[:, None].expand(B, A)
    tc = t.clamp(0, bank.T - 1)[:, None].expand(B, A)
    ag = bank.agents[scx, ar, tc]                       # (B, A, 5)
    av = bank.agents_valid[scx, ar, tc]                 # (B, A)
    asz = bank.agents_size[sc]                          # (B, A, 2)
    aty = bank.agents_type[sc]                          # (B, A)
    adx, ady = ag[..., 0] - x[:, None], ag[..., 1] - y[:, None]
    dist = torch.sqrt(adx * adx + ady * ady)
    seen = av & (dist <= oc.agent_radius)
    k = min(oc.num_agents, A)
    order = torch.where(seen, dist, torch.full_like(dist, float("inf"))).topk(k, largest=False).indices
    g = lambda z: torch.gather(z, 1, order)
    adx, ady = g(adx), g(ady)
    present = g(seen).to(torch.float32)
    lx = (adx * c[:, None] + ady * si[:, None]) / oc.pos_scale
    ly = (-adx * si[:, None] + ady * c[:, None]) / oc.pos_scale
    dyaw = wrap_angle(g(ag[..., 2]) - yaw[:, None])
    avx, avy = g(ag[..., 3]), g(ag[..., 4])
    vx = (avx * c[:, None] + avy * si[:, None]) / oc.agent_v_scale
    vy = (-avx * si[:, None] + avy * c[:, None]) / oc.agent_v_scale
    al = g(asz[..., 0]) / oc.size_scale
    aw = g(asz[..., 1]) / oc.size_scale
    oneh = torch.nn.functional.one_hot(g(aty).clamp(0, 3), 4).to(torch.float32)
    feats = torch.stack([lx, ly, torch.cos(dyaw), torch.sin(dyaw), vx, vy, al, aw], -1)
    feats = torch.cat([feats, oneh, present[..., None]], -1) * present[..., None]
    if k < oc.num_agents:
        feats = torch.cat([feats, torch.zeros(B, oc.num_agents - k, AGENT_FEATS, device=dev)], 1)
    parts.append(feats.reshape(B, -1))

    # --- rays
    parts.append(raycast(bank, sc, x, y, yaw, oc.num_rays, oc.ray_samples) / oc.ray_samples[-1])

    return torch.cat(parts, -1)
