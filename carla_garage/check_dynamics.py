"""Record the deploy chain on vehicle.snu.zoox (CARLA sync 0.05 s, 5 Hz decisions held 4 ticks, DeployChain = the
team's actuation + pedal map) for a 1:1 check against the minisim model (drivesim/check_dynamics_fit.py).
Usage: check_dynamics.py <port> <out.npz>

Runs (all saved per tick: t, x, y, yaw [rad], v, pitch [deg], a_cmd, k_cmd (policy / CARLA frame: yaw' = yaw + k d),
throttle, brake, steer, front wheel steer [deg], collision, run id):
  brake   from ~8 m/s, a in {-1, -2, -3, -4, -5, -6, -8} held to a stop (-5 and below: stop_request -> brake 1.0)
  launch  restart after a stop, a in {0.5, 1, 2, 3}
  vmax    a = 2 for 12 s with the rl launch's v_max (30 km/h x 1.2 = 10 m/s)
  steer   at v in {2, 4, 6, 8, 10}: curvature steps (1 s, then the opposite 1 s, then lane keeping), |k| up to
          min(0.46, 3 / v^2), speed held by a P controller on the accel command
  random  policy-like commands: accel held 0.6-3 s from a mix (cruise, brake, hard brake, high accel, stop + launch),
          curvature = pure pursuit on the lane + noise and occasional steps, |k v^2| <= 3; 4 flat spots x 60 s
  slope   the same random driving at 3 spots with 4-15 deg pitch
"""
import math
import sys

import carla
import numpy as np

from deploy_chain import DeployChain

port, out = int(sys.argv[1]), sys.argv[2]
DT, HOLD = 0.05, 4
rng = np.random.default_rng(0)
cl = carla.Client("127.0.0.1", port)
cl.set_timeout(120.0)
w = cl.get_world()
s = w.get_settings()
s.synchronous_mode, s.fixed_delta_seconds = True, DT
w.apply_settings(s)
m = w.get_map()
bp = w.get_blueprint_library().find("vehicle.snu.zoox")
col_bp = w.get_blueprint_library().find("sensor.other.collision")


def starts(n, pitch_lo, pitch_hi, ahead=80.0, yaw_tol=3.0):
  out_ = []
  for wp in m.generate_waypoints(10.0):
    if wp.lane_type != carla.LaneType.Driving or wp.is_junction:
      continue
    if not pitch_lo <= abs(wp.transform.rotation.pitch) <= pitch_hi:
      continue
    ok, cur = True, wp
    for _ in range(int(ahead / 5)):
      nx = cur.next(5.0)
      if len(nx) != 1:
        ok = False
        break
      cur = nx[0]
      r = cur.transform.rotation
      if not abs(r.pitch) <= max(pitch_hi, 1.0) or abs((r.yaw - wp.transform.rotation.yaw + 180) % 360 - 180) > yaw_tol:
        ok = False
        break
    if ok and all(wp.transform.location.distance(o.location) > 50 for o in out_):
      t = wp.transform
      t.location.z += 0.5
      out_.append(t)
    if len(out_) == n:
      break
  return out_


FLAT = starts(4, 0.0, 1.0)
SLOPE = starts(3, 4.0, 15.0, ahead=60.0, yaw_tol=6.0)
print("flat starts", len(FLAT), "slope starts", len(SLOPE), flush=True)
REC = []


class Run:
  def __init__(self, at, rid, v_max=None):
    self.v = w.spawn_actor(bp, at)
    self.col = w.spawn_actor(col_bp, carla.Transform(), attach_to=self.v)
    self.hit = [False]
    self.col.listen(lambda e: self.hit.__setitem__(0, True))
    self.rid, self.ch = rid, DeployChain()
    if v_max is not None:
      self.ch.act.cfg.v_max = v_max
    for _ in range(40):
      self.v.apply_control(carla.VehicleControl(brake=1.0))
      w.tick()
    self.t = 0.0

  def state(self):
    tr, vel = self.v.get_transform(), self.v.get_velocity()
    yaw = math.radians(tr.rotation.yaw)
    sp = vel.x * math.cos(yaw) + vel.y * math.sin(yaw)          # signed forward speed
    return tr.location.x, tr.location.y, yaw, sp, tr.rotation.pitch

  def decision(self, a, k):
    """Hold (a, k) for one 0.2 s decision. k: policy / CARLA-frame curvature (ROS = -k)."""
    for _ in range(HOLD):
      x, y, yaw, sp, pitch = self.state()
      st, rs, th, br = self.ch.control(float(a), float(-k), False, max(sp, 0.0), DT, pitch)
      c = carla.VehicleControl(throttle=th, steer=st, brake=br)
      c.rear_steer = rs
      self.v.apply_control(c)
      ws = self.v.get_wheel_steer_angle(carla.VehicleWheelLocation.FL_Wheel)
      REC.append((self.t, x, y, yaw, sp, pitch, a, k, th, br, st, ws, float(self.hit[0]), self.rid))
      w.tick()
      self.t += DT
    return self.state()

  def pursuit(self, L=None):
    x, y, yaw, sp, _ = self.state()
    wp = m.get_waypoint(carla.Location(x=x, y=y), project_to_road=True)
    L = L or max(5.0, 1.0 * sp + 3.0)
    nx = wp.next(L)
    if not nx:
      return 0.0
    tgt = nx[0].transform.location
    alpha = math.atan2(tgt.y - y, tgt.x - x) - yaw
    return 2.0 * math.sin(alpha) / L

  def end(self):
    x, y, yaw, sp, pitch = self.state()
    REC.append((self.t, x, y, yaw, sp, pitch, np.nan, np.nan, 0, 0, 0, 0, float(self.hit[0]), self.rid))
    self.col.destroy()
    self.v.destroy()
    w.tick()


def speed_up(r, v_goal, k_extra=0.0):
  for _ in range(100):
    sp = r.state()[3]
    if abs(sp - v_goal) < 0.15:
      break
    r.decision(float(np.clip(1.5 * (v_goal - sp), -3, 2)), r.pursuit() + k_extra)


rid = 0
# --- brake steps (-5 and below go through stop_request: full brake in deploy)
for a_b in (-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -8.0):
  r = Run(FLAT[rid % len(FLAT)], rid)
  speed_up(r, 8.0)
  for _ in range(5):
    r.decision(0.0, r.pursuit())
  for _ in range(60):
    r.decision(a_b, r.pursuit())
    if r.state()[3] < 0.05:
      break
  for _ in range(5):
    r.decision(-1.0, 0.0)
  r.end()
  rid += 1
print("brake done", flush=True)
# --- restarts
for a_l in (0.5, 1.0, 2.0, 3.0):
  r = Run(FLAT[rid % len(FLAT)], rid)
  speed_up(r, 3.0)
  for _ in range(40):
    r.decision(-1.5, r.pursuit())
    if r.state()[3] < 0.05:
      break
  for _ in range(10):
    r.decision(-0.5, 0.0)
  for _ in range(15):
    r.decision(a_l, r.pursuit())
  r.end()
  rid += 1
print("launch done", flush=True)
# --- v_max ceiling of planner:=rl at 30 km/h
r = Run(FLAT[0], rid, v_max=30 / 3.6 * 1.2)
for _ in range(60):
  r.decision(2.0, r.pursuit())
r.end()
rid += 1
print("vmax done", flush=True)
# --- curvature steps
for v_s in (2.0, 4.0, 6.0, 8.0, 10.0):
  k_max = min(0.46, 3.0 / v_s ** 2)
  for frac in (0.25, 0.5, 1.0):
    k = frac * k_max
    if k * v_s * 1.0 > 0.6:                           # heading change per step <= ~35 deg (stay on the road)
      k = 0.6 / v_s
    r = Run(FLAT[rid % len(FLAT)], rid)
    r.ch.act.cfg.v_max = 12.0
    speed_up(r, v_s)
    for _ in range(3):
      r.decision(0.0, r.pursuit())
    for kk in (k, -k):
      for _ in range(5):
        sp = r.state()[3]
        r.decision(float(np.clip(1.5 * (v_s - sp), -2, 2)), kk)
    for _ in range(10):
      sp = r.state()[3]
      r.decision(float(np.clip(1.5 * (v_s - sp), -2, 2)), r.pursuit())
    r.end()
    rid += 1
print("steer done", flush=True)


def random_drive(at, n_dec):
  global rid
  r = Run(at, rid, v_max=10.0)
  a, left, k_off, k_left = 0.0, 0, 0.0, 0
  for _ in range(n_dec):
    sp = r.state()[3]
    if left <= 0:
      mode = rng.choice(["cruise", "brake", "hard", "high", "stop"], p=[0.35, 0.25, 0.08, 0.17, 0.15])
      a = {"cruise": rng.uniform(-0.5, 1.0), "brake": rng.uniform(-3.0, -0.8), "hard": rng.uniform(-8.0, -4.5),
           "high": rng.uniform(2.0, 3.5), "stop": -2.0}[mode]
      left = int(rng.integers(3, 15)) if mode != "stop" else 25
      stop_mode = mode == "stop"
    if sp > 9.5 and a > 0:
      a = -0.5
    if sp < 0.3 and a < 0 and not stop_mode:
      a = rng.uniform(0.5, 3.0)
    if stop_mode and sp < 0.05 and left < 12:                        # stand, then launch
      a = -0.5 if left > 6 else rng.uniform(0.5, 2.5)
    if k_left <= 0:
      k_off = rng.normal(0, 0.02) if rng.random() < 0.8 else rng.choice([-1, 1]) * rng.uniform(0.03, 0.12)
      k_left = int(rng.integers(2, 8))
    k = r.pursuit() + k_off
    k = float(np.clip(k, -min(0.46, 3.0 / max(sp, 0.5) ** 2), min(0.46, 3.0 / max(sp, 0.5) ** 2)))
    r.decision(a, k)
    left -= 1
    k_left -= 1
  r.end()
  rid += 1


for at in FLAT:
  random_drive(at, 300)
print("random done", flush=True)
for at in SLOPE:
  random_drive(at, 300)
print("slope done", flush=True)
np.savez(out, rec=np.array(REC, np.float64), cols=np.array("t x y yaw v pitch a_cmd k_cmd thr brk steer wsteer hit rid".split()))
s.synchronous_mode = False
w.apply_settings(s)
print("saved", len(REC), "ticks", flush=True)
