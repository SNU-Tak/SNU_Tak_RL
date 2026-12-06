"""PlanT-Flow RL policy (drivesim checkpoint) as a leaderboard agent on vehicle.snu.zoox, through the SNU deploy chain
(deploy_chain.py), for the 1:1 comparison with PDM-Lite / the sampling planner on the same routes and seeds.
The observation, history, BEV and safety projection are drivesim's own code (plantsim.plant_obs / hist_update /
h5_bank + BEV_SOURCE / project_action), run on a one-scenario live bank: CARLA world frame = the training frame, so no
frame flips except the chain's map-frame curvature (kappa_map = -kappa_policy, as snu_taxi_rl_planner).
Env: RL_CKPT (default runs/sim_v6/rl/rl_00350.pt), RL_PROJECT (1), RL_DEVICE (cpu)."""
import math
import os
import sys
import types

import numpy as np
import torch
import carla

from data_agent import DataAgent
from deploy_chain import DeployChain

PLANT2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PLANT2, "drivesim"))
import plantsim as P  # noqa: E402
from minisim import SimConfig  # noqa: E402

N_AG = 64            # live agent slots (plant_obs keeps the 40 nearest in PlanT's range ellipse)


def get_entry_point():
  return "RLAgent"


class LiveEnv:
  """The attributes plant_obs / corridor / project_action read from a PlantEnv, for one ego."""

  def __init__(self, bank):
    self.bank, self.cfg, self.device = bank, SimConfig(), torch.device("cpu")
    self.sc = torch.zeros(1, dtype=torch.long)
    z = lambda: torch.zeros(1)  # noqa: E731
    self.x, self.y, self.yaw, self.v, self.s, self.lat = z(), z(), z(), z(), z(), z()
    self.ag, self.ok = torch.zeros(1, N_AG, 5), torch.zeros(1, N_AG, dtype=torch.bool)

  def agent_state(self):
    return self.ag, self.ok


def live_bank(route_xy, town="snu_eng_upper"):
  """One-scenario bank: the town raster of training (h5_bank, also BEV_SOURCE), the route (0.5 m samples, CARLA
  frame), zoox size, N_AG agent slots filled by set_agents."""
  b = P.h5_bank(town)
  P.BEV_SOURCE = lambda key: P.bev_classes(b, key[:, 0].long() * 0, key[:, 1], key[:, 2], key[:, 3])
  b.route = torch.tensor(np.asarray(route_xy), dtype=torch.float32)[None]
  b.route_len, b.route_ds = torch.tensor([len(route_xy)]), 0.5
  b.ego_size = torch.tensor([P.EGO_SIZE])
  b.speed_limit = torch.zeros(1)
  b.agents_type = torch.zeros(1, N_AG, dtype=torch.long)
  b.agents_size = torch.ones(1, N_AG, 2)
  b.agents = torch.zeros(1, N_AG, 1, 5)              # only its shape is read (A)
  return b


def set_agents(env, rows):
  """rows: (x, y, yaw [rad], vx, vy, length, width, minisim type) nearest first, CARLA frame."""
  ag, ok = torch.zeros(1, N_AG, 5), torch.zeros(1, N_AG, dtype=torch.bool)
  for j, r in enumerate(rows[:N_AG]):
    ag[0, j] = torch.tensor(r[:5], dtype=torch.float32)
    ok[0, j] = True
    env.bank.agents_size[0, j] = torch.tensor(r[5:7], dtype=torch.float32)
    env.bank.agents_type[0, j] = int(r[7])
  env.ag, env.ok = ag, ok


class RLAgent(DataAgent):

  def _init(self, hd_map):
    super()._init(hd_map)
    ck = os.environ.get("RL_CKPT", os.path.join(PLANT2, "runs/sim_v6/rl/rl_00350.pt"))
    self.actor = P.make_actor(os.environ.get("RL_DEVICE", "cpu"), ck)
    self.actor.eval()
    self.project = os.environ.get("RL_PROJECT", "1") == "1"
    r = np.asarray(self._waypoint_planner.original_route_points, np.float64)[:, :2][::5]   # 10 / m -> 0.5 m
    self.env = LiveEnv(live_bank(r))
    self.route = r
    self.ri = 0                                        # route index hint (0.5 m samples)
    self.hist = torch.zeros(1, P.HIST_DIM)
    self.hist[:, -1] = 1.0                             # known flag; at rest (as RL's rest starts)
    self.chain = DeployChain()
    self.u, self.v_dec, self.cmd = None, 0.0, (0.0, 0.0)
    self.every = int(round(self.config.carla_fps / 5))

  def _localize(self, x, y):
    lo, hi = max(0, self.ri - 20), min(len(self.route) - 1, self.ri + 200)
    seg = self.route[lo:hi + 1]
    i = lo + int(np.argmin(np.hypot(seg[:, 0] - x, seg[:, 1] - y)))
    i = min(i, len(self.route) - 2)
    self.ri = i
    (ax, ay), (bx, by) = self.route[i], self.route[i + 1]
    tx, ty = bx - ax, by - ay
    L = max(math.hypot(tx, ty), 1e-6)
    t = ((x - ax) * tx + (y - ay) * ty) / L
    side = (tx * (y - ay) - ty * (x - ax)) / L                  # plantsim.corridor's sign
    return i * 0.5 + t, side

  def _decide(self, loc, yaw, v):
    e = self.env
    s, lat = self._localize(loc.x, loc.y)
    e.x[:], e.y[:], e.yaw[:], e.v[:], e.s[:], e.lat[:] = loc.x, loc.y, yaw, v, s, lat
    e.bank.speed_limit[:] = max(self._vehicle.get_speed_limit(), 20.0) / 3.6
    rows = []
    for a in self._world.get_actors():
      tid = a.type_id
      if a.id == self._vehicle.id or not (tid.startswith("vehicle") or tid.startswith("walker")):
        continue
      t = a.get_transform()
      d = t.location.distance(loc)
      if d < 70:
        vel, ext = a.get_velocity(), a.bounding_box.extent
        rows.append((d, t.location.x, t.location.y, math.radians(t.rotation.yaw), vel.x, vel.y,
                     2 * ext.x, 2 * ext.y, 1 if tid.startswith("walker") else 0))
    rows.sort()
    set_agents(e, [r[1:] for r in rows])
    if self.u is not None:                                      # history of the decision just executed
      self.hist = P.hist_update(self.hist, torch.tensor([self.v_dec]), torch.tensor([v]), self.u[:, 1])
    self.v_dec = v
    with torch.no_grad():
      obs = P.plant_obs(e.bank, e.sc, e.x, e.y, e.yaw, e.v, e.s, None, self.hist, agents=(e.ag, e.ok))
      u, _ = self.actor.sample(torch.zeros(1, P.act_dim(self.actor)), obs, n_samples=1)
      u = P.go_rule(u.clamp(-1, 1), torch.tensor([v], dtype=torch.float32))
      if self.project:
        u = P.project_action(e, u)
    self.u = u
    acs, ccs = e.cfg.action.accel_scale, e.cfg.action.curv_scale
    self.cmd = (float(u[0, 0]) * acs, -float(u[0, 1]) * ccs)    # (a, kappa map frame)

  def _get_control(self, input_data, plant):
    tick_data = self.tick_autopilot(input_data)
    ego_position = tick_data["gps"]
    route_np, _, _, _, _, _, _, speed_limit = self._waypoint_planner.run_step(ego_position)
    speed_limit = self.apply_speed_limit_mode(speed_limit)
    self.remaining_route = route_np[self.config.tf_first_checkpoint_distance:][::self.config.points_per_meter]
    self.remaining_route_original = self._waypoint_planner.original_route_points[self._waypoint_planner.route_index:][
        self.config.tf_first_checkpoint_distance:][::self.config.points_per_meter]
    ego_speed, compass = tick_data["speed"], tick_data["compass"]
    tr = self._vehicle.get_transform()
    if self.u is None or self.step % self.every == 0:
      self._decide(tr.location, math.radians(tr.rotation.yaw), ego_speed)
    a, k = self.cmd
    steer, rear, throttle, brake = self.chain.control(a, k, False, ego_speed, 1.0 / self.config.carla_fps,
                                                      tr.rotation.pitch)
    control = carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)
    control.rear_steer = rear
    self.steer, self.throttle, self.brake = control.steer, control.throttle, control.brake
    # labels save() reads (PDM-Lite sets them while planning)
    self.stop_sign_close = self.walker_close = self.vehicle_hazard = self.walker_hazard = False
    self.traffic_light_hazard = self.stop_sign_hazard = False
    self.walker_close_id = self.vehicle_affecting_id = self.walker_affecting_id = None
    self.junction = self.world_map.get_waypoint(tr.location).is_junction
    self.aim_wp = route_np[min(len(route_np) - 1, 4 * self.config.points_per_meter)]
    self.angle = self._get_angle_to(ego_position, compass, self.aim_wp) / 90
    command_route = self._command_planner.run_step(ego_position)
    i1, i2 = min(1, len(command_route) - 1), min(2, len(command_route) - 1)
    target_point, far_command = command_route[i1]
    next_target_point, next_far_command = command_route[i2]
    if (target_point != self.target_point_prev).all():
      self.target_point_prev = target_point
      self.commands.append(far_command.value)
      self.next_commands.append(next_far_command.value)
    target_speed = ego_speed + a * 0.2
    driving_data = self.save(target_point, next_target_point, steer, throttle, brake > 0, brake, target_speed,
                             speed_limit, tick_data, [target_speed, None, None, None])
    return control, driving_data
