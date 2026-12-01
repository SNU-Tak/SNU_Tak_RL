"""Standing-start traces of vehicle.snu.zoox through the deploy chain (sync 0.05 s) on a flat straight.
Usage: measure_launch.py <port> <out.npz> [restart]  -> per accel command: v, throttle, brake, gear per tick."""
import sys

import carla
import numpy as np

from deploy_chain import DeployChain

port, out = int(sys.argv[1]), sys.argv[2]
RESTART = len(sys.argv) > 3 and sys.argv[3] == "restart"
DT = 0.05
cl = carla.Client("127.0.0.1", port)
cl.set_timeout(120.0)
w = cl.get_world()
s = w.get_settings()
s.synchronous_mode, s.fixed_delta_seconds = True, DT
w.apply_settings(s)
start = carla.Transform(carla.Location(-57.7, -674.2, 0), carla.Rotation())
wp = w.get_map().get_waypoint(start.location)
start = wp.transform
start.location.z += 0.5
bp = w.get_blueprint_library().find("vehicle.snu.zoox")
res = {}
for a in (0.2, 0.5, 1.0, 1.5, 2.2):
  v = w.spawn_actor(bp, start)
  for _ in range(40):
    v.apply_control(carla.VehicleControl(brake=1.0))
    w.tick()
  ch, rec = DeployChain(), []
  if RESTART:                                          # drive to ~3 m/s, stop with the chain, wait 2 s, then launch
    for cmd in [1.0] * 60 + [-2.0] * 60 + [0.0] * 40:
      sp = v.get_velocity().length()
      st, rs, th, br = ch.control(cmd, 0.0, False, sp, DT, v.get_transform().rotation.pitch)
      c = carla.VehicleControl(throttle=th, steer=st, brake=br)
      c.rear_steer = rs
      v.apply_control(c)
      w.tick()
  for _ in range(100):                                 # 5 s
    sp = v.get_velocity().length()
    st, rs, th, br = ch.control(a, 0.0, False, sp, DT, v.get_transform().rotation.pitch)
    c = carla.VehicleControl(throttle=th, steer=st, brake=br)
    c.rear_steer = rs
    v.apply_control(c)
    w.tick()
    rec.append((sp, th, br, v.get_control().gear))
  res[f"a{a}"] = np.array(rec)
  v.destroy()
  w.tick()
np.savez(out, **res)
s.synchronous_mode = False
w.apply_settings(s)
for k, r in res.items():
  t_move = np.argmax(r[:, 0] > 0.02) * DT
  print(k, "first move %.2f s" % t_move, "throttle>0 at %.2f s" % (np.argmax(r[:, 1] > 0) * DT),
        "v@1s %.2f v@2s %.2f v@3s %.2f" % (r[20, 0], r[40, 0], r[60, 0]), "gears", sorted(set(r[:, 3].astype(int))))
