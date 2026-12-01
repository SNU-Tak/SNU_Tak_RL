"""Measure the deploy control chain on vehicle.snu.zoox (CARLA sync 0.05 s, CPU server ok): physics control dump,
launch dead time from rest, first-order lag tau of the realized accel. Usage: measure_chain.py <port> <out.json> [hi]
(hi: step sequence up to the throttle-1.0 ceiling, pedal map of 2026-11-30)
Flat straight: road 9 lane -1 (as the pedal-map measurement)."""
import json
import math
import sys

import carla
import numpy as np

from deploy_chain import DeployChain

port, out = int(sys.argv[1]), sys.argv[2]
HI = sys.argv[3:4] == ["hi"]
DT = 0.05
cl = carla.Client("127.0.0.1", port)
cl.set_timeout(120.0)
w = cl.get_world()
if "snu_eng_upper" not in w.get_map().name:
  w = cl.load_world("snu_eng_upper")
s = w.get_settings()
s.synchronous_mode, s.fixed_delta_seconds = True, DT
w.apply_settings(s)
m = w.get_map()


def flat_starts(n=4, ahead=80.0):
  """Start transforms with <= 1 deg pitch and < 3 deg heading change over the next ``ahead`` m (driving lanes)."""
  out = []
  for wp in m.generate_waypoints(20.0):
    if wp.lane_type != carla.LaneType.Driving or wp.is_junction:
      continue
    ok, cur = True, wp
    for _ in range(int(ahead / 5)):
      nx = cur.next(5.0)
      if len(nx) != 1:
        ok = False
        break
      cur = nx[0]
      r = cur.transform.rotation
      if abs(r.pitch) > 1.0 or abs((r.yaw - wp.transform.rotation.yaw + 180) % 360 - 180) > 3.0:
        ok = False
        break
    if ok and all(wp.transform.location.distance(o.location) > 50 for o in out):
      t = wp.transform
      t.location.z += 0.5
      out.append(t)
    if len(out) == n:
      break
  return out


STARTS = flat_starts()
start = STARTS[0]
bp = w.get_blueprint_library().find("vehicle.snu.zoox")


def physics(v):
  p = v.get_physics_control()
  d = {k: getattr(p, k) for k in ("max_rpm", "moi", "damping_rate_full_throttle", "damping_rate_zero_throttle_clutch_engaged",
                                  "damping_rate_zero_throttle_clutch_disengaged", "use_gear_autobox", "gear_switch_time",
                                  "clutch_strength", "final_ratio", "mass", "drag_coefficient")}
  d["torque_curve"] = [(c.x, c.y) for c in p.torque_curve]
  d["steering_curve"] = [(c.x, c.y) for c in p.steering_curve]
  d["gears"] = [(g.ratio, g.up_ratio, g.down_ratio) for g in p.forward_gears]
  d["wheels"] = [dict(max_steer=x.max_steer_angle, brake_torque=x.max_brake_torque, handbrake=x.max_handbrake_torque,
                      radius=x.radius, friction=x.tire_friction, damping=x.damping_rate) for x in p.wheels]
  return d


def run(cmds, at=None):
  """cmds: list of accel commands per 0.05 s tick (held). Returns (v, a_cmd, pitch) per tick."""
  v = w.spawn_actor(bp, at or start)
  for _ in range(40):                                # settle
    v.apply_control(carla.VehicleControl(brake=1.0))
    w.tick()
  ch = DeployChain()
  rec = []
  for a in cmds:
    sp = v.get_velocity().length()
    pitch = v.get_transform().rotation.pitch
    st, rs, th, br = ch.control(a, 0.0, False, sp, DT, pitch)
    c = carla.VehicleControl(throttle=th, steer=st, brake=br)
    c.rear_steer = rs
    v.apply_control(c)
    w.tick()
    rec.append((sp, a, pitch))
  phys = physics(v)
  v.destroy()
  w.tick()
  return np.array(rec), phys


def fit_tau(v, a, k0, k1):
  """Best first-order lag tau (sim step DT) of dv/dt to the clipped command over ticks k0..k1."""
  acc = np.diff(v) / DT
  best = None
  for tau in np.arange(0.0, 0.41, 0.01):
    ar, err = acc[k0 - 1], []
    for k in range(k0, k1):
      ar = ar + (np.clip(a[k], -6, 2.2) - ar) * (DT / (tau + DT))
      err.append(ar - acc[k])
    e = float(np.sqrt(np.mean(np.square(err))))
    if best is None or e < best[1]:
      best = (round(float(tau), 2), e)
  return best


res = {}
for a_l in (0.2, 0.5, 1.0, 2.0) + ((3.0,) if HI else ()):                        # launch: time to 0.2 m/s
  r, phys = run([a_l] * 60)
  k = int(np.argmax(r[:, 0] > 0.2))
  res[f"launch_a{a_l}"] = round(k * DT, 3) if r[:, 0].max() > 0.2 else None
res["physics"] = phys
raw = {}
for i, st in enumerate(STARTS):      # lag at several flat spots: speed up, then steps; commands held 0.2 s (5 Hz)
  dec = [1.0, -1.5, 0.5, -0.5, 1.5, -2.5, 0.0, 0.8, -1.0, 0.3, -0.3, 1.2, -2.0, 0.6, 0.0, -1.2]
  if HI:                             # mostly above the old 2.2 cap, braking in between to stay within the map's 9 m/s
    dec = [3.0, -2.0, 2.5, -3.0, 8.0, -2.5, 2.8, -1.5, 3.0, -3.5, 2.0, -1.0, 8.0, -3.0, 2.6, -2.0]
  seq = [1.0] * 70 + [0.0] * 20 + [a for a in dec * 2 for _ in range(4)]
  r, _ = run(seq, st)
  raw[f"run{i}"] = r
res["starts"] = [(round(t.location.x, 1), round(t.location.y, 1)) for t in STARTS]
np.savez(out.replace(".json", "_raw.npz"), **raw)
# lag: speed up to ~5 m/s, then steps +1 / -2 / +0.5 / -1, 1.5 s each
cmds = [1.5] * 80 + [0.0] * 20 + [1.0] * 30 + [-2.0] * 30 + [0.5] * 30 + [-1.0] * 30
r, _ = run(cmds)
res["lag_fit"] = fit_tau(r[:, 0], r[:, 1], 101, len(cmds) - 1)
res["lag_speed_range"] = [round(float(r[100:, 0].min()), 2), round(float(r[100:, 0].max()), 2)]
res["lag_pitch_deg"] = round(float(np.abs(r[100:, 2]).max()), 2)
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "physics"}))
s.synchronous_mode = False
w.apply_settings(s)
