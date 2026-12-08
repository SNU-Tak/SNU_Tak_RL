"""The SNU taxi deploy control chain without ROS, for leaderboard agents on vehicle.snu.zoox:
planner (accel, curvature [map frame, left +], stop_request)
  -> snu_taxi_actuation.Actuator (4WS wheel angles, speed reference, grade feedforward)
  -> lower_legacy pedal map inverse (lower_mapping.hpp; the numpy float32 reference of its test, bit-exact to the C++)
  -> carla_control_adapter (steer = clamp(-delta / delta_max), rear_steer likewise).
Not modelled: the adapter's watchdog / speed-safety overrides (they only act on missing / inconsistent localization).
Params: snu_taxi_bringup/config/snu_taxi_ad_params.yaml (snu_taxi_vehicle) + pedal_map_zoox.yaml."""
import math
import os
import sys

import numpy as np
import yaml

ORG = os.environ.get("SAMPLING_PLANNER_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "snu_taxi"))
sys.path.insert(0, f"{ORG}/snu_taxi_actuation")
from snu_taxi_actuation.actuation import Actuator, ActuationConfig  # noqa: E402

CFG = f"{ORG}/carla_snu_taxi_project/src/snu_taxi_bringup/config"
f32 = np.float32


def _clamp(x, lo, hi):
  return max(lo, min(hi, x))


class PedalMap:
  def __init__(self, path=f"{CFG}/pedal_map_zoox.yaml", a_max=8.0):
    pm = yaml.safe_load(open(path))["pedal_map"]
    g = lambda k, d=None: pm.get(k, pm.get("control_" + k, d))  # noqa: E731
    self.a_max = f32(a_max)
    self.band, self.brake_band = f32(g("accel_deadband", 0.01)), f32(g("brake_deadband", 0.05))
    self.thr_max, self.brk_max = f32(g("throttle_max", 0.75)), f32(g("brake_max", 0.6))
    self.hold = f32(g("stop_hold_brake", 0.18))
    self.speeds = [f32(x) for x in g("pedal_map_speeds")]
    self.tg = [f32(x) for x in g("pedal_map_throttle")]
    self.ta = [f32(x) for x in g("pedal_map_throttle_accel")]
    self.bg = [f32(x) for x in g("pedal_map_brake")]
    self.ba = [f32(x) for x in g("pedal_map_brake_accel")]

  def _row(self, table, ncol, v):
    s, n = self.speeds, len(self.speeds)
    i0 = i1 = 0
    w = f32(0.0)
    if v >= s[-1]:
      i0 = i1 = n - 1
    elif v > s[0]:
      while i1 < n and s[i1] < v:
        i1 += 1
      i0 = i1 - 1
      w = (v - s[i0]) / max(f32(1e-6), s[i1] - s[i0])
    return [(f32(1.0) - w) * table[i0 * ncol + c] + w * table[i1 * ncol + c] for c in range(ncol)]

  @staticmethod
  def _invert(xs, ys, y, sign):
    n = len(xs)
    if n == 1 or sign * (y - ys[0]) <= f32(0.0):
      return xs[0]
    i = 1
    while i < n - 1 and sign * (y - ys[i]) > f32(0.0):
      i += 1
    dy = ys[i] - ys[i - 1]
    t = (y - ys[i - 1]) / dy if abs(dy) > f32(1e-6) else f32(1.0)
    return xs[i - 1] + t * (xs[i] - xs[i - 1])

  def pedals(self, a_cmd, v, v_target):
    """(throttle, brake) for a drive command; = test_lower_mapping._ref_pedals with v known."""
    a = _clamp(f32(a_cmd), -self.a_max, self.a_max)
    thr = brk = f32(0.0)
    vv = max(f32(0.0), f32(v))
    trow = self._row(self.ta, len(self.tg), vv)
    for i in range(1, len(self.tg)):
      trow[i] = max(trow[i], trow[i - 1] + f32(1e-4))
    a0 = trow[0]
    if a > a0 + self.band:
      thr = _clamp(self._invert(self.tg, trow, a, f32(1.0)), f32(0.0), self.thr_max)
    elif a < a0 - max(self.band, self.brake_band):
      brow = self._row(self.ba, len(self.bg), vv)
      bx, by = [f32(0.0)], [a0]
      for i in range(len(self.bg)):
        bx.append(self.bg[i])
        by.append(min(brow[i], by[i] - f32(1e-4)))
      brk = _clamp(self._invert(bx, by, a, f32(-1.0)), f32(0.0), self.brk_max)
    if self.hold > 0 and f32(v_target) < f32(0.05) and f32(v) < f32(0.5):
      thr, brk = f32(0.0), max(brk, self.hold)
    return float(thr), float(brk)


class DeployChain:
  def __init__(self):
    veh = yaml.safe_load(open(f"{CFG}/snu_taxi_ad_params.yaml"))
    veh = next(v for k, v in veh.items() if "vehicle" in k)
    veh = veh.get("ros__parameters", veh)
    self.df_max = math.radians(veh.get("vehicle_delta_f_max_deg", 30.0))
    self.dr_max = math.radians(veh.get("vehicle_delta_r_max_deg", 30.0))
    # speed_cap_mps of snu_taxi_eval common_args (11.11 = 40 km/h, every planner); the launch then sets the chain
    # v_max to cap + 1 (snu_taxi_ad_carla.launch.py). SPEED_CAP_MPS=0: no cap, v_max = vehicle_v_max (8.33)
    cap = float(os.environ.get("SPEED_CAP_MPS", "11.11"))
    self.act = Actuator(ActuationConfig(wheelbase=veh.get("vehicle_wheelbase", 2.5), delta_max=self.df_max,
                                        v_max=cap + 1.0 if cap > 0 else veh.get("vehicle_v_max", 8.33),
                                        speed_cap=max(cap, 0.0)))
    self.pm = PedalMap()

  def control(self, accel, curvature, stop_request, v, dt, carla_pitch_deg):
    """-> (steer, rear_steer, throttle, brake) for carla.VehicleControl."""
    out = self.act.step(accel, curvature, stop_request, v, dt, pitch=-math.radians(carla_pitch_deg))  # ROS: + = nose down
    steer = _clamp(-out.delta_f / self.df_max, -1.0, 1.0)
    rear = _clamp(-out.delta_r / self.dr_max, -1.0, 1.0) if self.dr_max > 1e-6 else 0.0
    if out.stop_request:
      return steer, rear, 0.0, 1.0
    thr, brk = self.pm.pedals(out.accel, v, out.v_target)
    return steer, rear, thr, brk


if __name__ == "__main__":     # self-check: bit-exact vs the colleague's float32 reference (test_lower_mapping._ref_pedals)
  import ast
  import types
  src = open(f"{ORG}/carla_snu_taxi_project/src/snu_taxi_lower_controller/tests/test_lower_mapping.py").read()
  fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_ref_pedals")
  ns = {"math": math}
  exec(compile(ast.Module([fn], []), "ref", "exec"), ns)
  rt = yaml.safe_load(open(f"{CFG}/pedal_map_zoox.yaml"))["pedal_map"]
  P = types.SimpleNamespace(a_max=8.0, **{k[len("control_"):] if k.startswith("control_pedal") else k: v
                                          for k, v in rt.items()})
  ch = DeployChain()
  bad = 0
  for a in np.linspace(-9, 9, 721):
    for v in (0.0, 0.3, 1.0, 2.7, 5.56, 8.0, 12.0):
      for vt in (0.0, 0.04, 2.0):
        bad += ch.pm.pedals(float(a), v, vt) != ns["_ref_pedals"](np, float(a), v, P, vt)
  assert bad == 0, bad
  st = ch.control(1.0, 0.1, False, 3.0, 0.05, 0.0)
  assert st[0] < 0 and st[1] > 0 and st[2] > 0 and st[3] == 0, st   # left turn: CARLA steer < 0, rear opposite
  print("deploy_chain self-check ok", st)
