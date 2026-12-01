"""Judges: at-fault collision, off road, progress.

The at-fault rule follows nuPlan's, with conditions tested in this order:

  1. ego stopped: not at fault;  the other agent stopped, or a static object: at fault;
  2. the other agent behind the ego: not at fault;  the ego's front bumper hits it: at fault;
  3. side contact: at fault only if the ego is off its lane (here: more than 1 m from the route)
     or touches non-drivable area.

The first rule that applies to a contact decides it. A contact that is nobody's fault -- being hit
from behind by a replayed car -- is still counted as a collision, which is why the collision rate
in the tables can exceed the at-fault rate.
"""
import math

import torch

from .geometry import box_corners, obb_overlap
from .obs import drivable_at

FRONT_CONE = math.radians(55.0)     # a contact within this cone of straight ahead is "front bumper"
# vehicle-vehicle contacts: both boxes this much shorter and narrower [m] (0.15 per side). CARLA bounding boxes are
# larger than the meshes that collide (close passes of the 1:1 CARLA runs, no CARLA collision, overlapped by up to
# ~0.3 m); = extract_carla --contact-shrink. Walkers keep the full boxes (user 2026-11-30).
VEH_SHRINK = 0.3
TURN_KAPPA = 0.05                  # |curvature| [1/m] (radius <= 20 m) of a turn that has to yield to crossing traffic


def on_drivable(bank, sc, x, y, yaw, length, width, tol=True):
    """Are all four corners of the ego box inside the drivable area?"""
    c = box_corners(x, y, yaw, length, width)            # (B, 4, 2)
    ok = drivable_at(bank, sc, c[..., 0], c[..., 1], tol=tol)
    return ok.all(-1)


def offroad_judge(bank, sc, x, y, yaw, length, width):
    """Off road: a corner outside the drivable area, with the raster's one-pixel tolerance."""
    return ~on_drivable(bank, sc, x, y, yaw, length, width, tol=True)


def logged_agents(bank, sc, t):
    """The logged agents of scenario ``sc`` at step ``t``: states (B, A, 5) and validity (B, A)."""
    B, A = sc.shape[0], bank.agents.shape[1]
    ar = torch.arange(A, device=sc.device)[None, :].expand(B, A)
    scx = sc[:, None].expand(B, A)
    tc = t.clamp(0, bank.T - 1)[:, None].expand(B, A)
    return bank.agents[scx, ar, tc], bank.agents_valid[scx, ar, tc]


def collision_judge(bank, sc, x, y, yaw, v, lat, t, cfg, off_road=None, agents=None, kappa=None):
    """Returns (collision, at_fault), both bool tensors of shape (B,).

    ``off_road`` is the off-road judge's verdict for the same state; the side-contact rule needs
    it, and the step has already computed it. ``agents`` = (states, valid) when the agents are not the log
    (reactive agents); default: the log at ``t``. ``kappa`` = the ego's commanded curvature [1/m]: a turning ego
    (|kappa| >= TURN_KAPPA) that touches a moving vehicle crossing its path (heading > 45 deg apart) failed to yield.
    """
    dev = bank.route.device
    B = x.shape[0]
    A = bank.agents.shape[1]
    ag, av = agents if agents is not None else logged_agents(bank, sc, t)
    asz = bank.agents_size[sc]
    aty = bank.agents_type[sc]

    el = bank.ego_size[sc, 0][:, None].expand(B, A)
    ew = bank.ego_size[sc, 1][:, None].expand(B, A)
    sh = (aty != 1).float() * VEH_SHRINK                 # vehicles / static only, per pair
    hit = av & obb_overlap(x[:, None].expand(B, A), y[:, None].expand(B, A), yaw[:, None].expand(B, A),
                           el - sh, ew - sh,
                           ag[..., 0], ag[..., 1], ag[..., 2], asz[..., 0] - sh, asz[..., 1] - sh)

    # where the contact is, in the ego's frame
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    dx, dy = ag[..., 0] - x[:, None], ag[..., 1] - y[:, None]
    lx = dx * c + dy * s
    ly = -dx * s + dy * c
    behind = lx < cfg.rear_frac * (el / 2)
    frontal = (lx > 0) & (torch.atan2(ly.abs(), lx.clamp(min=1e-6)) < FRONT_CONE)

    ego_stopped = (v < cfg.stop_speed)[:, None].expand(B, A)
    ag_speed = torch.sqrt(ag[..., 3] ** 2 + ag[..., 4] ** 2)
    ag_stopped = ag_speed < cfg.stop_speed
    is_static = aty == 3
    if off_road is None:
        off_road = offroad_judge(bank, sc, x, y, yaw, bank.ego_size[sc, 0], bank.ego_size[sc, 1])
    off_lane = ((lat.abs() > cfg.lane_tol) | off_road)[:, None].expand(B, A)

    crossing_turn = torch.zeros_like(ag_stopped)
    if kappa is not None:
        rel = torch.atan2(torch.sin(ag[..., 2] - yaw[:, None]), torch.cos(ag[..., 2] - yaw[:, None])).abs()
        crossing_turn = (kappa.abs() >= TURN_KAPPA)[:, None] & (rel > math.pi / 4)

    fault = torch.zeros(B, A, dtype=torch.bool, device=dev)
    done = ~hit                                          # pairs not in contact need no rule
    for cond, verdict in ((ego_stopped, False),
                          (ag_stopped | is_static, True),
                          (crossing_turn, True),         # e.g. a left turn across oncoming straight traffic
                          (behind, False),
                          (frontal, True),
                          (torch.ones_like(done), off_lane)):
        take = hit & ~done & cond
        if verdict is True:
            fault = fault | take
        elif verdict is not False:
            fault = fault | (take & verdict)
        done = done | take
    return hit.any(1), fault.any(1)


def progress_step(s_prev, s_now, s_end):
    """Progress along the route in one step, capped at the point where the expert ended."""
    a = s_prev.minimum(s_end)
    b = s_now.minimum(s_end)
    return (b - a).clamp(min=0.0)


def score(at_fault, offroad, progress_ratio):
    """score = [no at-fault collision] x [no off-road] x progress ratio."""
    clean = (~at_fault) & (~offroad)
    return clean.to(progress_ratio.dtype) * progress_ratio
