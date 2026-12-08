"""PDM-Lite (AutoPilot / DataAgent) with its planning replaced by the SNU sampling planner
(github.com/SNU-Tak/snu_taxi_sampling_planner, deploy default): same sensors, route, data saving and the same low-level
controllers (PDM-Lite's longitudinal + lateral PID), only target speed and path come from the sampling planner. For a 1:1
comparison with data_agent.py on the same routes / seeds.
Env: SAMPLING_PLANNER_ROOT (dir holding snu_taxi_sampling_planner/, snu_taxi_actuation/), SAMPLING_MAP_DIR (offline map:
lanes/graph.yaml, map frame = CARLA with y flipped), SAMPLING_V_NOM [m/s] (deploy default 5.56) or "limit": cruise at
the (random) speed limit, and the deploy chain's actuation v_max = limit x 1.2 as the rl launch sets it (snu_v4)."""
import math
import os
import sys

import numpy as np
import carla
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.timer import GameTime

from data_agent import DataAgent
from deploy_chain import DeployChain

_ROOT = os.environ.get("SAMPLING_PLANNER_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "snu_taxi"))
sys.path[:0] = [f"{_ROOT}/snu_taxi_sampling_planner", f"{_ROOT}/snu_taxi_actuation"]
from snu_taxi_sampling_planner.planner import SamplingPlanner, Params  # noqa: E402
from snu_taxi_sampling_planner.drivable import DrivableGrid  # noqa: E402

MAP_DIR = os.environ.get("SAMPLING_MAP_DIR", f"{_ROOT}/snu_taxi_offline_route/snu_taxi_offline_map/assets/snu_upper_eng_v1_sp")   # = snu_taxi_eval common_args map_dir (+ Shoulder / Parking)


def get_entry_point():
  return "SamplingAgent"


class SamplingAgent(DataAgent):

  def _init(self, hd_map):
    super()._init(hd_map)
    v_nom = os.environ.get("SAMPLING_V_NOM", "5.56")
    self.v_nom_limit = v_nom == "limit"
    self.sp = SamplingPlanner(Params(v_nom=5.56 if self.v_nom_limit else float(v_nom)),
                              DrivableGrid.from_map_dir(MAP_DIR) if MAP_DIR else None)
    # SAMPLING_CHAIN=deploy: (accel, curvature) through the SNU deploy chain (needs EGO_BLUEPRINT=vehicle.snu.zoox);
    # else (pid): PDM-Lite's own speed / steering PIDs track the planner's v_target and path
    self.chain = DeployChain() if os.environ.get("SAMPLING_CHAIN", "pid") == "deploy" else None
    self.sp_cmd, self.sp_every = None, int(round(self.config.carla_fps / 5))  # 5 Hz decisions, held in between

  def _objects(self, ego_loc):
    out = []
    for a in self._world.get_actors():
      if a.id == self._vehicle.id or not (a.type_id.startswith("vehicle") or a.type_id.startswith("walker")):
        continue
      t = a.get_transform()
      if t.location.distance(ego_loc) > 70:
        continue
      v, e = a.get_velocity(), a.bounding_box.extent
      cls = 8 if a.type_id.startswith("walker") else 0     # /perception/objects class (nuScenes order, 8 pedestrian)
      out.append([a.id, t.location.x, -t.location.y, -math.radians(t.rotation.yaw), v.x, -v.y, 2 * e.x, 2 * e.y, cls])
    return np.asarray(out, dtype=np.float64).reshape(-1, 9)

  def _get_control(self, input_data, plant):
    tick_data = self.tick_autopilot(input_data)
    ego_position = tick_data["gps"]
    route_np, route_wp, _, distance_to_next_traffic_light, next_traffic_light, distance_to_next_stop_sign, \
        next_stop_sign, speed_limit = self._waypoint_planner.run_step(ego_position)
    speed_limit = self.apply_speed_limit_mode(speed_limit)
    self.remaining_route = route_np[self.config.tf_first_checkpoint_distance:][::self.config.points_per_meter]
    self.remaining_route_original = self._waypoint_planner.original_route_points[self._waypoint_planner.route_index:][
        self.config.tf_first_checkpoint_distance:][::self.config.points_per_meter]
    ego_speed, compass = tick_data["speed"], tick_data["compass"]

    if self.sp_cmd is None or self.step % self.sp_every == 0:
      if self.v_nom_limit:
        self.sp.p.v_nom = float(speed_limit)
        if self.chain is not None:
          self.chain.act.cfg.v_max = 1.2 * float(speed_limit)
      loc = self._vehicle.get_location()
      i = self._waypoint_planner.route_index                        # route window 60 m back .. 150 m ahead: the planner
      # 60 m back (eval: the whole route from the spawn): traffic behind must project onto the line (rear / alongside)
      r = np.asarray(self._waypoint_planner.original_route_points[max(0, i - 600):i + 1500], np.float64)[:, :2]
      self.sp.set_route(np.stack([r[:, 0], -r[:, 1]], 1))           # projects globally; CARLA -> map frame (y flipped)
      self.sp_cmd = self.sp.plan((loc.x, -loc.y, -compass, ego_speed), self._objects(loc), GameTime.get_time())
    c = self.sp_cmd
    if c.stop_request or c.path_xy is None:
      brake, target_speed, path = True, 0.0, route_np
    else:
      target_speed = float(c.info["v_target"])
      brake = c.accel <= -4.0 or target_speed < 0.05
      p = np.stack([c.path_xy[:, 0], -c.path_xy[:, 1]], 1)            # map -> CARLA
      s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
      q = np.arange(0.0, s[-1], 1.0 / self.config.points_per_meter)  # route_np spacing, for the lookahead index
      path = np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1]), np.full(len(q), ego_position[2])], 1)
    # hazard flags PDM-Lite sets in get_brake_and_target_speed (saved as labels): the sampling planner has none
    self.stop_sign_close = self.walker_close = self.vehicle_hazard = self.walker_hazard = False
    self.traffic_light_hazard = self.stop_sign_hazard = False
    self.walker_close_id = self.vehicle_affecting_id = self.walker_affecting_id = None
    self.ego_blocked_for_ticks = 0                                      # no PDM-Lite "creep when blocked" override
    self.junction = self.world_map.get_waypoint(self._vehicle.get_location()).is_junction

    control = carla.VehicleControl()
    if self.chain is not None:
      steer, rear, throttle, control_brake = self.chain.control(
          c.accel, c.curvature, c.stop_request or c.path_xy is None, ego_speed, 1.0 / self.config.carla_fps,
          self._vehicle.get_transform().rotation.pitch)
      control.steer, control.rear_steer, control.throttle, control.brake = steer, rear, throttle, control_brake
      self.aim_wp = path[min(len(path) - 1, 4 * self.config.points_per_meter)]   # labels save() reads (set by _get_steer)
      self.angle = self._get_angle_to(ego_position, compass, self.aim_wp) / 90
    else:
      throttle, control_brake = self._longitudinal_controller.get_throttle_and_brake(brake, target_speed, ego_speed)
      steer = self._get_steer(path, ego_position, compass, ego_speed)
      control.steer, control.throttle, control.brake = steer, throttle, float(brake or control_brake)
      if control.throttle == 0 and ego_speed < self.config.minimum_speed_to_prevent_rolling_back:
        control.brake = 1
    self.steer, self.throttle, self.brake = control.steer, control.throttle, control.brake

    command_route = self._command_planner.run_step(ego_position)
    i1, i2 = min(1, len(command_route) - 1), min(2, len(command_route) - 1)
    target_point, far_command = command_route[i1]
    next_target_point, next_far_command = command_route[i2]
    if (target_point != self.target_point_prev).all():
      self.target_point_prev = target_point
      self.commands.append(far_command.value)
      self.next_commands.append(next_far_command.value)
    speed_reduced_by_obj = [target_speed, None, None, None]
    driving_data = self.save(target_point, next_target_point, steer, throttle, brake, control_brake, target_speed,
                             speed_limit, tick_data, speed_reduced_by_obj)
    return control, driving_data
