"""SNU test-scenario events for data collection (ours, 2026-12-01): the variant families of the team's final validation
set (SNU-Tak/snu_taxi_eval), at random places along the route and, when the route passes one, at the real bus stops /
junctions, with parameters drawn from ranges around the eval values (not the eval configs themselves).
SNU_EVENTS=1 turns it on; SNU_EVENT_W "onc,lead,bus,jct" weights (default 1,1.2,1.0,1).

One event at a time, the next 50-150 m of ego progress after the previous ended. Scripted actors follow a fixed path
at a fixed speed (pure pursuit steering + set_target_velocity, like the eval director) and never react to the ego:
  onc  (straight D1)  oncoming car 60-100 m ahead on the opposite lane, 4-8 m/s, body 0-1.5 m over the centre line
  lead (D2/D3/D4, J2) a new car 15-40 m ahead in the ego lane, moving at 4-7 m/s (else the background car ahead):
       brakes at 2-4 m/s^2 and
       stands 2-6 s then goes / stands 20-60 s / crawls at 1.4-2 m/s
  bus  (A/B/D, Bonc, C/opp) at a real stop on the route ahead (p 0.6 when there is one) or anywhere: A in the bay
       0-1 m into the lane, stays; B stopped in the lane, goes at 6 m/s after 10-30 s; D in the bay, pulls out
       (1 m/s^2 to 6 m/s) when the ego is 2.5-6 s from it. B + p 0.3 an oncoming car passing the bus 3-6 s before the
       ego, + p 0.1 a car standing on the opposite lane next to the bus (no way to pass: wait and follow)
  jct  (J1)            at the next junction 30-120 m ahead: a car from another entry lane whose path crosses / merges
       into the ego's, 3-6 m/s, reaching the conflict point dt in [-3, 3] s from the ego
Pedestrians (crosswalk / jaywalk profiles) are background_walkers'.
"""
import json
import math
import os
import random

import carla
import py_trees

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import AtomicBehavior

LANE_HALF, CAR_HALF_W, BUS_HALF_W = 1.75, 0.95, 1.6
SPOTS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "snu_spots.json")))
HZ = 20


def lane_path(wp, length, step=1.0):
    pts, cur = [wp.transform.location], wp
    for _ in range(int(length / step)):
        nx = cur.next(step)
        if not nx:
            break
        cur = nx[0]
        pts.append(cur.transform.location)
    return pts


def shifted(pts, off):
    """Points shifted sideways by off (+ = right of the direction of travel, CARLA frame)."""
    out = []
    for i, p in enumerate(pts):
        q = pts[min(i + 1, len(pts) - 1)] if i + 1 < len(pts) else p
        o = pts[max(i - 1, 0)] if i + 1 >= len(pts) else p
        dx, dy = q.x - o.x, q.y - o.y
        n = math.hypot(dx, dy) or 1.0
        out.append(carla.Location(p.x - dy / n * off, p.y + dx / n * off, p.z))
    return out


class Follower:
    """Drives an actor along pts at a commanded speed: pure pursuit steering, speed set directly (no reaction)."""

    def __init__(self, actor, pts, wheelbase=2.9, accel=2.0):
        self.a, self.pts, self.wb, self.acc = actor, pts, wheelbase, accel
        self.i, self.v = 0, 0.0
        ms = [w.max_steer_angle for w in actor.get_physics_control().wheels if w.max_steer_angle > 0]
        self.max_steer = math.radians(ms[0] if ms else 70.0)

    def step(self, v_target, dt=1.0 / HZ):
        tf = self.a.get_transform()
        loc, yaw = tf.location, math.radians(tf.rotation.yaw)
        dv = v_target - self.v
        self.v += max(-self.acc * dt, min(self.acc * dt, dv)) if dv > 0 else max(dv, -8.0 * dt)
        while self.i + 1 < len(self.pts) and self.pts[self.i + 1].distance(loc) < self.pts[self.i].distance(loc):
            self.i += 1
        if self.i >= len(self.pts) - 2:
            return False
        L = max(4.0, 1.2 * self.v)
        j = self.i
        while j + 1 < len(self.pts) and self.pts[j].distance(loc) < L:
            j += 1
        tgt = self.pts[j]
        alpha = math.atan2(tgt.y - loc.y, tgt.x - loc.x) - yaw
        delta = math.atan2(2.0 * self.wb * math.sin(alpha), L)
        st = max(-1.0, min(1.0, delta / self.max_steer))
        self.a.apply_control(carla.VehicleControl(throttle=0.0, steer=st, brake=0.0 if self.v > 0.05 else 1.0))
        f = tf.get_forward_vector()
        self.a.set_target_velocity(carla.Vector3D(f.x * self.v, f.y * self.v, f.z * self.v))
        return True


class SnuEvents(AtomicBehavior):

    def __init__(self, ego_actor, route, name="SnuEvents"):
        super().__init__(name)
        self._ego = ego_actor
        self._map = CarlaDataProvider.get_map()
        self._route = [self._map.get_waypoint(t.location) for t, _ in route]
        self._accum = [0.0]
        for a, b in zip(route[:-1], route[1:]):
            self._accum.append(self._accum[-1] + a[0].location.distance(b[0].location))
        self._tm_port = CarlaDataProvider.get_traffic_manager_port()
        self._w = [float(x) for x in os.environ.get("SNU_EVENT_W", "1,1.2,1.0,1").split(",")]
        self._kinds = ["onc", "lead", "bus", "jct"]
        self._ri, self._tick = 0, 0
        self._next_at = random.uniform(30.0, 80.0)
        self._ev = None
        self.log = []

    # --- geometry
    def _ego_progress(self):
        loc = CarlaDataProvider.get_location(self._ego)
        window = range(self._ri, min(self._ri + 50, len(self._route)))
        self._ri = min(window, key=lambda i: self._route[i].transform.location.distance(loc))
        return self._accum[self._ri], loc

    def _route_idx(self, ego_s, ahead):
        for i in range(self._ri, len(self._route)):
            if self._accum[i] - ego_s >= ahead:
                return i
        return None

    def _s_of(self, loc, lo=None, hi=None, max_d=4.0):
        """Route arclength of the route point nearest loc (None if farther than max_d)."""
        rng = range(lo or self._ri, min(hi or len(self._route), len(self._route)))
        if not rng:
            return None
        i = min(rng, key=lambda k: self._route[k].transform.location.distance(loc))
        return self._accum[i] if self._route[i].transform.location.distance(loc) < max_d else None

    def _ego_v(self):
        v = self._ego.get_velocity()
        return math.hypot(v.x, v.y)

    def _spawn(self, bp, tf, physics=True):
        tf = carla.Transform(carla.Location(tf.location.x, tf.location.y, tf.location.z + 0.4), tf.rotation)
        a = CarlaDataProvider.request_new_actor(bp, tf, rolename="background", actor_category="car", tick=False)
        if a is not None:
            a.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
        return a

    @staticmethod
    def _tf_at(pts, i=0):
        p, q = pts[i], pts[min(i + 1, len(pts) - 1)]
        return carla.Transform(p, carla.Rotation(yaw=math.degrees(math.atan2(q.y - p.y, q.x - p.x))))

    # --- events (each returns a dict with 'actors' (removed at the end), 'tick' (callable), 'until')
    def _ev_onc(self, ego_s, dist=None, v=None, p=None):
        i = self._route_idx(ego_s, dist or random.uniform(60, 100))
        if i is None or self._route[i].is_junction:
            return None
        wp = self._route[i]
        opp = wp.get_left_lane()
        if opp is None or opp.lane_type != carla.LaneType.Driving or opp.lane_id * wp.lane_id > 0:
            return None
        p = p if p is not None else (random.uniform(0.0, 0.6) if random.random() < 0.7 else random.uniform(0.6, 1.5))
        pts = shifted(lane_path(opp, 160), -(LANE_HALF - CAR_HALF_W + p))   # its left = towards the centre line
        a = self._spawn(random.choice(["vehicle.tesla.model3", "vehicle.lincoln.mkz_2020", "vehicle.audi.a2"]),
                        self._tf_at(pts))
        if a is None:
            return None
        f, v = Follower(a, pts), v or random.uniform(4.0, 8.0)
        a.apply_control(carla.VehicleControl(hand_brake=False))
        return {"kind": "onc", "p": round(p, 2), "v": round(v, 1), "actors": [a], "until": self._tick + 30 * HZ,
                "tick": lambda: f.step(v)}

    def _ev_lead(self, ego_s, ego_loc):
        ego_tf = self._ego.get_transform()
        fw = ego_tf.get_forward_vector()
        best = None
        for veh in CarlaDataProvider.get_world().get_actors().filter("vehicle.*"):
            if veh.id == self._ego.id or veh.attributes.get("role_name") != "background":
                continue
            d = veh.get_location() - ego_tf.location
            lon, lat = d.x * fw.x + d.y * fw.y, -d.x * fw.y + d.y * fw.x
            yaw = abs((veh.get_transform().rotation.yaw - ego_tf.rotation.yaw + 180) % 360 - 180)
            if 10 < lon < 50 and abs(lat) < 1.5 and yaw < 30 and (best is None or lon < best[0]):
                best = (lon, veh)
        # own car first: borrowed background cars are removed by BackgroundActivity's BG_STUCK_S once they stand
        spawned, veh = [], None
        i = self._route_idx(ego_s, random.uniform(15, 40))
        if i is not None and not self._route[i].is_junction:
            veh = self._spawn("vehicle.tesla.model3", self._route[i].transform)
        if veh is not None:
            spawned, v0 = [veh], random.uniform(4.0, 7.0)
        elif best is not None:
            veh = best[1]
            veh.set_autopilot(False, self._tm_port)
            vv = veh.get_velocity()
            v0 = max(math.hypot(vv.x, vv.y), 3.0)
        else:
            return None
        veh.apply_control(carla.VehicleControl(hand_brake=False))
        f = Follower(veh, lane_path(self._map.get_waypoint(veh.get_location()), 400))
        f.v = v0                                                              # a moving lead from the first tick
        mode = random.choices(["brake", "stand", "crawl"], weights=[0.4, 0.3, 0.3])[0]
        st = {"phase": "go", "t": 0, "brake_after": random.randint(1 * HZ, 4 * HZ)}
        dec = random.uniform(2.0, 4.0) if mode == "brake" else 2.0
        hold = random.uniform(2, 6) * HZ if mode == "brake" else random.uniform(20, 60) * HZ
        v_crawl = random.uniform(1.4, 2.0)

        def tick():
            st["t"] += 1
            if mode == "crawl":
                return f.step(v_crawl if st["t"] > st["brake_after"] else v0)
            if st["phase"] == "go" and st["t"] > st["brake_after"]:
                st["phase"], st["t0"] = "brake", st["t"]
            if st["phase"] == "brake":
                f.acc = 1.5
                f.v = max(0.0, f.v - dec / HZ)
                f.step(f.v)
                if f.v <= 0.0:
                    st["phase"], st["t0"] = "stop", st["t"]
                return True
            if st["phase"] == "stop":
                veh.set_target_velocity(carla.Vector3D())
                veh.apply_control(carla.VehicleControl(brake=1.0))
                if st["t"] - st["t0"] > hold:
                    st["phase"] = "go2"
                return True
            return f.step(v0)

        return {"kind": "lead", "mode": mode, "decel": round(dec, 1), "hold_s": round(hold / HZ, 1),
                "actors": spawned, "borrowed": [] if spawned else [veh], "until": self._tick + int(hold) + 30 * HZ,
                "tick": tick}

    def _ev_bus(self, ego_s):
        real = []
        for kind_ in ("bus_bay", "bus_lane"):
            for x, y, yaw, sid in SPOTS[kind_]:
                s = self._s_of(carla.Location(x, y, 0), max_d=6.0)
                if s is not None and 40 < s - ego_s < 120:
                    real.append((kind_, x, y, yaw, sid))
        variant = random.choices(["A", "B", "D"], weights=[0.35, 0.35, 0.3])[0]
        use_real = [r for r in real if r[0] == ("bus_lane" if variant == "B" else "bus_bay")]
        if use_real and random.random() < 0.6:
            _, x, y, yaw, sid = random.choice(use_real)
            wpz = self._map.get_waypoint(carla.Location(x, y, 0))
            tf = carla.Transform(carla.Location(x, y, wpz.transform.location.z), carla.Rotation(yaw=yaw))
            p = 0.0
        else:
            i = self._route_idx(ego_s, random.uniform(40, 80))
            if i is None or any(self._route[k].is_junction for k in range(max(0, i - 15), min(len(self._route), i + 15))):
                return None
            wp, sid = self._route[i], "random"
            p = random.uniform(0.0, 1.0)
            off = 0.0 if variant == "B" else LANE_HALF + BUS_HALF_W - p
            r = wp.transform.get_right_vector()
            tf = carla.Transform(wp.transform.location + carla.Location(r.x * off, r.y * off, 0), wp.transform.rotation)
        bus = self._spawn(random.choice(["vehicle.snu.bus_5511", "vehicle.snu.bus_5513", "vehicle.snu.bus_5516"]), tf)
        if bus is None:
            return None
        k = min(range(self._ri, len(self._route)), key=lambda i: self._route[i].transform.location.distance(tf.location))
        lane_wp = self._route[k]                                              # the ego's lane (the nearest lane can be
        pts = [tf.location] + lane_path(lane_wp, 200)[6:]                       # the opposite one, Bmat): pull out into it
        f = Follower(bus, pts, wheelbase=5.5, accel=1.0)
        actors, extra = [bus], []
        st = {"go": False, "t": 0}
        dwell = random.uniform(10, 30) * HZ
        ttc = random.uniform(2.5, 6.0)
        s_bus = self._s_of(tf.location, max_d=8.0) or (ego_s + 60)
        onc = opp = None
        if variant == "B" and random.random() < 0.3:                          # Bonc
            dt_onc = random.uniform(3.0, 6.0)
            onc = {"dt": dt_onc, "ev": None}
        elif variant == "B" and random.random() < 0.1 / 0.7:                  # C / opp: the other side blocked (10 %)
            ol = lane_wp.get_left_lane()
            if ol is not None and ol.lane_type == carla.LaneType.Driving and ol.lane_id * lane_wp.lane_id < 0:
                opp = self._spawn("vehicle.tesla.model3", ol.transform)
                if opp is not None:
                    extra.append(opp)

        def tick():
            st["t"] += 1
            if onc is not None and onc["ev"] is None:
                s_now = self._accum[self._ri]
                t_ego = (s_bus - s_now) / max(self._ego_v(), 1.0)
                d_onc = 6.0 * max(t_ego - onc["dt"], 0.0)                     # a 6 m/s car this far past the bus
                if d_onc < 90.0:                                              # passes it dt s before the ego
                    onc["ev"] = self._ev_onc(s_now, dist=(s_bus - s_now) + max(d_onc, 10.0), v=6.0, p=0.0) or False
                    if onc["ev"]:
                        actors.extend(onc["ev"]["actors"])
            if onc is not None and onc["ev"]:
                onc["ev"]["tick"]()
            if variant == "A":
                return True
            if not st["go"]:
                if variant == "B" and st["t"] > dwell:
                    st["go"] = True
                if variant == "D":
                    t_e = (s_bus - self._accum[self._ri]) / max(self._ego_v(), 0.5)
                    if 0 < t_e < ttc:
                        st["go"] = True
                if st["go"]:
                    bus.apply_control(carla.VehicleControl(hand_brake=False))
                else:
                    return True
            return f.step(6.0)

        return {"kind": "bus", "variant": variant + ("onc" if onc else "") + ("opp" if extra else ""), "stop": sid,
                "p": round(p, 2), "actors": actors + extra, "until": self._tick + 70 * HZ, "tick": tick}

    def _ev_jct(self, ego_s):
        j0 = next((i for i in range(self._ri, len(self._route))
                   if self._route[i].is_junction and 30 < self._accum[i] - ego_s < 120), None)
        if j0 is None:
            return None
        j1 = j0
        while j1 + 1 < len(self._route) and self._route[j1 + 1].is_junction:
            j1 += 1
        ego_pts = [self._route[k].transform.location for k in range(max(0, j0 - 10), min(len(self._route), j1 + 30))]
        entry_ego = self._route[max(0, j0 - 1)].transform.location
        cands = []
        for en, ex in self._route[j0].get_junction().get_waypoints(carla.LaneType.Driving):
            if en.transform.location.distance(entry_ego) < 4.0:
                continue                                                      # the ego's own entry
            path = lane_path(en, en.transform.location.distance(ex.transform.location) * 2 + 40)
            best = min(((a.distance(b), ia, ib) for ia, a in enumerate(path) for ib, b in enumerate(ego_pts)),
                       key=lambda z: z[0])
            if best[0] < 1.5:
                cands.append((en, path, best[1], best[2]))
        if not cands:
            return None
        en, path, ic, ie = random.choice(cands)
        back, cur = [], en
        for _ in range(40):                                                   # 40 m upstream of the entry
            pv = cur.previous(1.0)
            if not pv:
                break
            cur = pv[0]
            back.append(cur.transform.location)
        pts = back[::-1] + path
        ic += len(back)
        a = self._spawn(random.choice(["vehicle.tesla.model3", "vehicle.lincoln.mkz_2020"]), self._tf_at(pts))
        if a is None:
            return None
        f = Follower(a, pts)
        v_o, dt = random.choice([3.0, 4.5, 6.0]), random.uniform(-3.0, 3.0)
        s_conf = self._accum[max(0, j0 - 10) + ie]
        d_car = sum(pts[k].distance(pts[k + 1]) for k in range(ic))
        st = {"go": False}

        def tick():
            if not st["go"]:
                t_ego = (s_conf - self._accum[self._ri]) / max(self._ego_v(), 1.0)
                if t_ego > 0 and t_ego + dt <= d_car / v_o:                   # car arrives dt s after the ego (dt<0 first)
                    st["go"] = True
                    a.apply_control(carla.VehicleControl(hand_brake=False))
                    f.v = v_o
                return True
            return f.step(v_o)

        return {"kind": "jct", "v": v_o, "dt": round(dt, 1), "actors": [a], "until": self._tick + 40 * HZ,
                "tick": tick}

    # --- loop
    def update(self):
        self._tick += 1
        ego_s, ego_loc = self._ego_progress()
        ev = self._ev
        if ev is None and ego_s >= self._next_at and self._tick % 10 == 0:
            kind = random.choices(self._kinds, weights=self._w)[0]
            try:
                ev = {"onc": lambda: self._ev_onc(ego_s), "lead": lambda: self._ev_lead(ego_s, ego_loc),
                      "bus": lambda: self._ev_bus(ego_s), "jct": lambda: self._ev_jct(ego_s)}[kind]()
            except RuntimeError:
                ev = None
            if ev is None:
                self._next_at = ego_s + 10.0
            else:
                self._ev = ev
                info = {k: v for k, v in ev.items() if k not in ("actors", "borrowed", "until", "tick")}
                self.log.append((self._tick, info))
                print(f"SNU event {info} at route {ego_s:.0f} m", flush=True)
        elif ev is not None:
            alive = True
            try:
                alive = ev["tick"]() is not False
            except RuntimeError:
                alive = False
            gone = all(not a.is_alive or a.get_location().distance(ego_loc) > 150
                       for a in ev["actors"] + ev.get("borrowed", [])) and \
                self._tick - self.log[-1][0] > 10 * HZ
            if self._tick >= ev["until"] or not alive or gone:
                self._end(ev)
                self._next_at = ego_s + random.uniform(50.0, 150.0)
        return py_trees.common.Status.RUNNING

    def _end(self, ev):
        for a in ev["actors"]:
            try:
                if a.is_alive:
                    CarlaDataProvider.remove_actor_by_id(a.id)
            except RuntimeError:
                pass
        for a in ev.get("borrowed", []):                                     # background cars go back to the TM
            try:
                if a.is_alive:
                    a.set_autopilot(True, self._tm_port)
            except RuntimeError:
                pass
        self._ev = None

    def terminate(self, new_status):
        if self._ev is not None:
            self._end(self._ev)
        super().terminate(new_status)


def from_env(ego_actor, route):
    return SnuEvents(ego_actor, route) if os.environ.get("SNU_EVENTS", "0") == "1" else None
