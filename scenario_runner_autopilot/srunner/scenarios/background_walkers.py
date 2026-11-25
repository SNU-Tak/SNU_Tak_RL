"""
Background pedestrians for data collection / evaluation (BACKGROUND_WALKERS=<max active walkers>).

Walkers are spawned on the sidewalks 25-70 m ahead of the ego along its route and steered every tick by this
behavior (no CARLA walker AI: it segfaults on large maps like Town12, and has no navmesh on most of them).
Each walker follows its sidewalk; with probability WALKER_CROSS_PROB it starts crossing the road towards the
opposite sidewalk once the ego is 12-45 m away (jaywalking; the short trigger distances are the sudden ones),
20% of the crossers run.
"""
import math
import os
import random

import carla
import py_trees

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import AtomicBehavior


def _sidewalk(wp, side):
    """Sidewalk waypoint on the 'right' (same direction side) or 'left' (across the road) of a driving waypoint."""
    w, flipped = wp, False
    for _ in range(12):
        nxt = w.get_right_lane() if (side == "right") != flipped else w.get_left_lane()
        if nxt is None:
            return None
        if nxt.lane_type == carla.LaneType.Sidewalk:
            return nxt
        if nxt.lane_id * w.lane_id < 0:  # crossed the center line: "outwards" is now the other lane side
            flipped = not flipped
        w = nxt
    return None


def _flat(v):
    n = math.hypot(v.x, v.y) or 1.0
    return carla.Vector3D(v.x / n, v.y / n, 0.0)


class BackgroundWalkers(AtomicBehavior):

    def __init__(self, ego_actor, route, max_walkers, cross_prob=0.5, name="BackgroundWalkers"):
        super().__init__(name)
        self._ego = ego_actor
        self._map = CarlaDataProvider.get_map()
        self._route = [self._map.get_waypoint(t.location) for t, _ in route]
        self._accum = [0.0]
        for a, b in zip(route[:-1], route[1:]):
            self._accum.append(self._accum[-1] + a[0].location.distance(b[0].location))
        self._max = max_walkers
        self._cross_prob = cross_prob
        self._walkers = []  # dicts: actor, along (+1/-1 sidewalk direction), speed, cross (None|dict)
        self._route_index = 0
        self._tick = 0

    def _ego_progress(self):
        loc = CarlaDataProvider.get_location(self._ego)
        window = range(self._route_index, min(self._route_index + 50, len(self._route)))
        self._route_index = min(window, key=lambda i: self._route[i].transform.location.distance(loc))
        return self._accum[self._route_index], loc

    def _spawn(self, ego_dist):
        ahead = [i for i in range(self._route_index, len(self._route)) if 25 < self._accum[i] - ego_dist < 70]
        if not ahead:
            return
        road_wp = self._route[random.choice(ahead)]
        side = random.choice(["right", "left"])
        start, goal = _sidewalk(road_wp, side), _sidewalk(road_wp, "left" if side == "right" else "right")
        if start is None:
            return
        loc = start.transform.location + carla.Location(z=1.0)
        actor = CarlaDataProvider.request_new_actor("walker.pedestrian.*", carla.Transform(loc), rolename="background",
                                                    actor_category="pedestrian", tick=False)
        if actor is None:
            return
        cross = None
        if random.random() < self._cross_prob:
            target = goal.transform.location if goal else loc + (road_wp.transform.location - loc) * 2.0
            run = random.random() < 0.2
            cross = {"trigger": random.uniform(12, 45), "dir": _flat(target - loc), "len": loc.distance(target) + 1.0,
                     "speed": random.uniform(2.5, 4.0) if run else random.uniform(1.0, 2.5), "start": None}
        self._walkers.append({"actor": actor, "along": random.choice([1, -1]), "speed": random.uniform(0.8, 1.6),
                              "cross": cross, "chk": (loc, self._tick), "turned": False})

    @staticmethod
    def _touching(loc, vehicles, margin=0.3):
        """Walker inside a vehicle's oriented bounding box (+margin). Walkers never dodge cars (that is the ego's job),
        but one that touches a car is removed: otherwise it keeps pushing into it, e.g. into a stopped ego, producing a
        collision every tick (one such route blew an evaluator up to 30 GB and OOM-killed the PC)."""
        for tf, ext in vehicles:
            dx, dy = loc.x - tf.location.x, loc.y - tf.location.y
            yaw = math.radians(tf.rotation.yaw)
            fx, fy = dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)
            if abs(fx) < ext.x + margin and abs(fy) < ext.y + margin:
                return True
        return False

    def _steer(self, w, ego_loc):
        loc = w["actor"].get_location()
        c = w["cross"]
        if c is not None and c["start"] is None and loc.distance(ego_loc) < c["trigger"]:
            c["start"] = loc
        if c is not None and c["start"] is not None and loc.distance(c["start"]) < c["len"]:
            w["actor"].apply_control(carla.WalkerControl(c["dir"], c["speed"]))
            return
        side_wp = self._map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
        if side_wp is None or side_wp.transform.location.distance(loc) > 3.0:  # off the sidewalk, e.g. after crossing
            # never park on the road: keep walking out in the crossing direction (despawned once far / behind)
            out = c["dir"] if c is not None else carla.Vector3D()
            w["actor"].apply_control(carla.WalkerControl(out, w["speed"] if c is not None else 0.0))
            return
        w["actor"].apply_control(carla.WalkerControl(_flat(side_wp.transform.get_forward_vector() * w["along"]),
                                                     w["speed"]))

    STALL_TICKS, STALL_MOVE = 60, 0.3   # 3 s at 20 Hz, [m]

    def _stalled(self, w):
        """A walker that cannot go on (its way is blocked: a curb, a parked car, a bus stop shelter) used to keep
        pushing forever, standing in the lane, and the expert waited: 40 % of the 2026-11 SNU frames were such stops.
        Stalled for STALL_TICKS: the first time it turns back the way it came (a pedestrian steps back to the sidewalk),
        the second time it is removed. Returns True to remove."""
        loc0, t0 = w["chk"]
        if self._tick - t0 < self.STALL_TICKS:
            return False
        loc = w["actor"].get_location()
        w["chk"] = (loc, self._tick)
        if loc.distance(loc0) >= self.STALL_MOVE or self._on_sidewalk(loc):
            return False
        if w["turned"]:
            return True
        w["turned"] = True
        c = w["cross"]
        if c is not None and c["start"] is not None:      # back to where the crossing started
            c["dir"] = carla.Vector3D(-c["dir"].x, -c["dir"].y, 0.0)
            c["len"] = loc.distance(c["start"]) + 1.0
            c["start"] = loc
        w["along"] = -w["along"]
        return False

    def _on_sidewalk(self, loc):
        """Standing on the sidewalk far from the ego's path is fine (not a stall worth acting on)."""
        side_wp = self._map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
        return side_wp is not None and side_wp.transform.location.distance(loc) < 1.0

    def update(self):
        self._tick += 1
        ego_dist, ego_loc = self._ego_progress()
        keep = []
        world = CarlaDataProvider.get_world()
        vehicles = [(v.get_transform(), v.bounding_box.extent) for v in world.get_actors().filter("vehicle.*")
                    if v.get_location().distance(ego_loc) < 130] if self._walkers else []
        for w in self._walkers:
            d = w["actor"].get_location().distance(ego_loc)
            behind = (w["actor"].get_location() - ego_loc).dot(self._ego.get_transform().get_forward_vector()) < -30
            if d > 120 or behind or self._touching(w["actor"].get_location(), vehicles) or self._stalled(w):
                CarlaDataProvider.remove_actor_by_id(w["actor"].id)
            else:
                self._steer(w, ego_loc)
                keep.append(w)
        self._walkers = keep
        if self._tick % 10 == 0 and len(self._walkers) < self._max:  # at most 2 spawns per second
            self._spawn(ego_dist)
        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        for w in self._walkers:
            CarlaDataProvider.remove_actor_by_id(w["actor"].id)
        self._walkers = []
        super().terminate(new_status)


def from_env(ego_actor, route):
    """BackgroundWalkers if BACKGROUND_WALKERS > 0, else None.
    Both env vars may be comma lists: one value is drawn per route (random is seeded per route by the evaluator),
    e.g. BACKGROUND_WALKERS=0,4,6,8,10,12 WALKER_CROSS_PROB=0.2,0.3,0.4,0.5,0.6"""
    n = int(random.choice(os.environ.get("BACKGROUND_WALKERS", "0").split(",")))
    if n <= 0:
        return None
    return BackgroundWalkers(ego_actor, route, n, float(random.choice(os.environ.get("WALKER_CROSS_PROB", "0.5").split(","))))


if __name__ == "__main__":  # self-check of the contact geometry: python background_walkers.py
    car = (carla.Transform(carla.Location(10, 0, 0), carla.Rotation(yaw=90)), carla.Vector3D(2.4, 1.0, 0.8))
    assert BackgroundWalkers._touching(carla.Location(10.9, 2.0, 0), [car])       # beside the long side (yaw 90)
    assert not BackgroundWalkers._touching(carla.Location(12.0, 0.0, 0), [car])   # 2 m off the side
    assert not BackgroundWalkers._touching(carla.Location(10.0, 3.0, 0), [car])   # 0.6 m past the bumper
    assert BackgroundWalkers._touching(carla.Location(10.0, 2.6, 0), [car])       # at the bumper
    print("background_walkers self-check OK")
