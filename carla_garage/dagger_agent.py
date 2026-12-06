"""DAgger collection (ours, 2026-12-06): the PlanT policy (RL_CKPT, as rl_agent.py) and the SNU sampling planner
(as sampling_agent.py, the expert) both decide at 5 Hz; one of them drives, in DAGGER_SEG s segments, the expert with
probability DAGGER_BETA (default 0.3, else the policy). Every saved frame carries the expert's command as the label:
measurements "expert_u" = [a / 8, kappa / 0.46] in the policy's frame (kappa_policy = -kappa_map), "driver" = policy /
expert. extract_carla.py turns them into the window's label_u; train_bc.py imitates label_u where a window has it.
The states are the ones the policy visits (and recovers from), the labels what the expert would do there.
Env: RL_CKPT, RL_PROJECT, RL_DEVICE (rl_agent.py), DAGGER_BETA, DAGGER_SEG (3.0), plus sampling_agent.py's."""
import math
import os

import numpy as np
import torch
import carla
from srunner.scenariomanager.timer import GameTime

import rl_agent as R
from sampling_agent import SamplingAgent


def get_entry_point():
  return "DaggerAgent"


class DaggerAgent(SamplingAgent):
  _localize = R.RLAgent._localize
  _decide = R.RLAgent._decide

  def _init(self, hd_map):
    super()._init(hd_map)                                       # sampling planner (+ deploy chain)
    ck = os.environ.get("RL_CKPT", os.path.join(R.PLANT2, "runs/sim_v12/bc/best.pt"))
    self.actor = R.P.make_actor(os.environ.get("RL_DEVICE", "cpu"), ck)
    self.actor.eval()
    self.project = os.environ.get("RL_PROJECT", "1") == "1"
    r = np.asarray(self._waypoint_planner.original_route_points, np.float64)[:, :2][::5]
    self.env = R.LiveEnv(R.live_bank(r))
    self.route, self.ri = r, 0
    self.hist = torch.zeros(1, R.P.HIST_DIM)
    self.hist[:, -1] = 1.0
    self.u, self.v_dec, self.cmd = None, 0.0, (0.0, 0.0)
    self.beta = float(os.environ.get("DAGGER_BETA", "0.3"))
    self.seg_steps = int(round(float(os.environ.get("DAGGER_SEG", "3.0")) * self.config.carla_fps))
    self.rng = np.random.default_rng()
    self.driver = "policy"
    self.extra_labels = {}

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
    loc = tr.location
    if self.step % self.seg_steps == 0:
      self.driver = "expert" if self.rng.random() < self.beta else "policy"
    if self.sp_cmd is None or self.step % self.sp_every == 0:
      i = self._waypoint_planner.route_index                    # expert: exactly sampling_agent.py's call
      r = np.asarray(self._waypoint_planner.original_route_points[max(0, i - 600):i + 1500], np.float64)[:, :2]
      self.sp.set_route(np.stack([r[:, 0], -r[:, 1]], 1))
      self.sp_cmd = self.sp.plan((loc.x, -loc.y, -compass, ego_speed), self._objects(loc), GameTime.get_time())
      self._decide(loc, math.radians(tr.rotation.yaw), ego_speed)   # policy: rl_agent.py's decision (self.cmd)
      c = self.sp_cmd
      acs, ccs = self.env.cfg.action.accel_scale, self.env.cfg.action.curv_scale
      a_exp = -acs if (c.stop_request or c.path_xy is None) else float(np.clip(c.accel, -acs, acs))
      k_exp = 0.0 if c.path_xy is None else float(np.clip(-c.curvature / ccs, -1.0, 1.0))
      self.u_exp = torch.tensor([[a_exp / acs, k_exp]])
      if self.driver == "expert":                               # the history must hold what was executed
        self.u = self.u_exp.clone()
      self.extra_labels = {"expert_u": [a_exp / acs, k_exp], "driver": self.driver}
    c = self.sp_cmd
    if self.driver == "expert":
      steer, rear, throttle, brake = self.chain.control(c.accel, c.curvature, c.stop_request or c.path_xy is None,
                                                        ego_speed, 1.0 / self.config.carla_fps, tr.rotation.pitch)
    else:
      a, k = self.cmd
      steer, rear, throttle, brake = self.chain.control(a, k, False, ego_speed, 1.0 / self.config.carla_fps,
                                                        tr.rotation.pitch)
    control = carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)
    control.rear_steer = rear
    self.steer, self.throttle, self.brake = control.steer, control.throttle, control.brake
    self.stop_sign_close = self.walker_close = self.vehicle_hazard = self.walker_hazard = False
    self.traffic_light_hazard = self.stop_sign_hazard = False
    self.walker_close_id = self.vehicle_affecting_id = self.walker_affecting_id = None
    self.ego_blocked_for_ticks = 0
    self.junction = self.world_map.get_waypoint(loc).is_junction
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
    target_speed = ego_speed + float(self.u_exp[0, 0]) * self.env.cfg.action.accel_scale * 0.2
    driving_data = self.save(target_point, next_target_point, steer, throttle, brake > 0, brake, target_speed,
                             speed_limit, tick_data, [target_speed, None, None, None])
    return control, driving_data
