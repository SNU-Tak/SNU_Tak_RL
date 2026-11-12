"""Configuration for minisim.

Simulator constants are defined here: action bounds, the observation layout, the reward
weights, and the judge thresholds.

A configuration travels with a checkpoint (``SimConfig.to_dict`` / ``SimConfig.from_dict``), so a
policy is always evaluated in the simulator it was trained in.
"""
from dataclasses import dataclass, field, fields, is_dataclass


def _ray_samples():
    """Distances along a ray at which the drivable area is tested.

    Dense near the car, coarse far away: 0.5 m apart out to 4 m, then 2 m, then 4 m out to 30 m.
    A far hit can therefore lie up to 4 m past the true edge.
    """
    s = [0.5 * i for i in range(1, 9)]          # 0.5 ... 4.0, 0.5 m apart
    s += [6.0, 8.0, 10.0]                       # 2 m apart
    s += [14.0, 18.0, 22.0, 26.0, 30.0]         # 4 m apart
    return tuple(s)


# 12 points, 2 m to 50 m ahead along the route
_ROUTE_OFFSETS = (2.0, 4.0, 6.0, 9.0, 12.0, 16.0, 20.0, 25.0, 30.0, 36.0, 43.0, 50.0)


@dataclass
class ObsConfig:
    """What the policy sees. The sizes here add up to the observation dimension."""
    route_offsets: tuple = _ROUTE_OFFSETS       # 12 points -> 24 numbers
    num_agents: int = 16                        # nearest agents kept, 13 numbers each
    agent_radius: float = 60.0                  # agents further away are not seen [m]
    num_rays: int = 32                          # rays to the drivable-area edge
    ray_samples: tuple = field(default_factory=_ray_samples)

    # scales used to normalise the observation; fixed numbers, so no running statistics are needed
    v_scale: float = 15.0
    pos_scale: float = 50.0
    agent_v_scale: float = 15.0
    size_scale: float = 5.0
    curv_scale: float = 0.05
    lat_scale: float = 5.0

    # The previous action and the ego's past trajectory are deliberately NOT in the observation.
    # These inputs can provide shortcuts that do not encode the current driving situation.


@dataclass
class ActionConfig:
    """The action is normalised to [-1, 1] in both components and scaled by these bounds."""
    accel_scale: float = 8.0                    # |a| <= 8 m/s^2 (CARLA expert brakes up to ~8; was 6)
    curv_scale: float = 0.46                    # |kappa| <= 0.46 1/m: SNU zoox as symmetric 4WS, 2*tan(30 deg)/2.5 m
    v_max: float = 30.0                         # speed is clipped to [0, v_max]


@dataclass
class RewardConfig:
    """r_t = progress*ds - 10[at fault] - 10[off road] - lateral*max(|e|-1,0)*dt - comfort*||du||^2."""
    progress: float = 0.1
    collision: float = -10.0                    # an at-fault collision
    offroad: float = -10.0
    lateral: float = -0.05                      # per metre beyond lateral_free, per second
    lateral_free: float = 1.0                   # no lateral penalty within 1 m of the route
    comfort: float = -0.02                      # on the change of the normalised action
    terminate_on_collision: bool = True         # an at-fault collision ends the episode
    terminate_on_offroad: bool = True


@dataclass
class SimConfig:
    dt: float = 0.1
    obs: ObsConfig = field(default_factory=ObsConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    # judges
    stop_speed: float = 0.2                     # below this a vehicle counts as stopped [m/s]
    offroad_tol_px: int = 1                     # one-pixel tolerance on the drivable raster
    lane_tol: float = 1.0                       # "off its lane": more than 1 m from the route [m]
    rear_frac: float = 0.0                      # contact behind this fraction of the half-length
    #                                             (0.0: behind the box centre) is "from behind"

    def to_dict(self):
        return _to_dict(self)

    @classmethod
    def from_dict(cls, d):
        return _from_dict(cls, d)


def _to_dict(obj):
    out = {}
    for f in fields(obj):
        v = getattr(obj, f.name)
        out[f.name] = _to_dict(v) if is_dataclass(v) else (list(v) if isinstance(v, tuple) else v)
    return out


def _from_dict(cls, d):
    kw = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        v = d[f.name]
        if f.name in ("obs", "action", "reward"):
            kw[f.name] = _from_dict({"obs": ObsConfig, "action": ActionConfig, "reward": RewardConfig}[f.name], v)
        elif isinstance(v, list):
            kw[f.name] = tuple(v)
        else:
            kw[f.name] = v
    return cls(**kw)
