"""PlanT-Flow control policy in minisim: observation, policy, reward, action projection, 5 Hz env.

Policy: PlanT 2.0 object-token encoder (weights from a PlanT-Flow checkpoint) + PolicyFlow flow head over one
control action u = (a / 8 m/s^2, kappa / 0.46 1/m), decided at 5 Hz and held for 2 sim steps (0.1 s each). With
chain=True (RL default) each sim step goes through CHAIN, the measured deploy control chain (lag, accel range, launch
delay), before minisim's kinematic model.

Observation (flat, so PolicyFlow's replay buffer can hold it), all in the ego frame of PlanT (x forward):
    ego      3      speed [m/s], speed limit [m/s], DEST_FAR (constant: a slot kept for the deploy layout; the
                    model ignores it since 2026-12-01, stopping at the destination is the deploy node's rule)
    route    20x2   route points 2.5 m .. 21.5 m ahead, 1 m apart (PlanT's route_original)
    rays     32     distance to the drivable-area edge [m], up to 30 (critic only since the BEV is back)
    objects  40x7   [PlanT class, x, y, yaw deg, speed km/h, width, length], PlanT's range ellipse cut at 64 m, nearest first
    history  17     last 5 decisions newest first (start speed [m/s], a / 8, kappa / curv_scale), time stopped [s],
                    known flag (0 = history blanked, BC --hist-drop)
    BEV key  4      scenario index, x, y, yaw: the policy renders PlanT's 128 x 128 BEV (0.5 m, road / sidewalk /
                    markings / white broken; no objects, as in PlanT 2.0) from the bank's raster bits 3-5 (CARLA h5);
                    a deployment node sets BEV_SOURCE to its own renderer. Not a critic feature.
Token order in the transformer is PlanT's [plan x2, BEV, speed limit, route, objects]: the BEV goes through
PlanT's pretrained ResNet18 again (it was replaced by the rays up to round 13), ego speed and the history are added
to the speed-limit token through zero-initialised layers, so a loaded
checkpoint starts out computing exactly what it was trained to.

Reward, per 0.2 s decision = DriveRL's (arXiv 2609.06055, appendix A.4) + our changes (marked 'ours'; summary in
reports/training/REWARD_AND_SCORE.md):
    r = h + (1 - d) * (g + shaping) + (1/H) * prod_k q_k,   H = (T - 1) / DECISION = 75,   d = [hard event this decision]
  h  off-road (minisim's judge): 0.5 (ours) x -2 (1 + 5 tanh(2 clamp(v/40, 0, 1))) (off_road.py:211-217);
     collision (ours, paper: -1): 2 x the off-road penalty at the decision's max speed, for a NEW contact of the ego
     box with any agent box (whoever is at fault, rear-ended included) while the ego moves > 0.05 m/s. Both end the episode; that step pays h only.
     No take-back of reward paid earlier. minisim's at-fault flag is kept for the metrics only.
  g  goal: +0.5 once when the ego centre comes within 1.5 m of the goal (tested every 0.1 s sim step); no termination.
     Goal (A.3, goal_position_utils): the expert's logged position at tau in (t_start, T-1], P(tau) ~ tau - t_start + 1.
  shaping (ours): W_GOALDIST x increment of -(route distance left to the goal)/(distance at start); sums to 1.
  q_k, k in {cross_lane, centerline, curb, comfort, ttc, overspeed}:
     cross_lane  0.4 when the ego box touches a solid lane marking (white / yellow, raster bit 2) (off_road.py:218)
     centerline  1 - 0.25 clamp(d / (d + 1.75 - w/2), 0, 1), d = |lateral offset from the route|, w = ego width;
                 1 while cross_lane fires (center_line.py:290-308)
     curb        0.5 clamp(1 - 0.7 sqrt(v / 11.11), 0.3, 1) when the ego box grown by 0.7 m on every side has a
                 perimeter point off the drivable area, else 1 (center_line.py:269-287)
     comfort     0.5 if a gate fails on the executed motion (0.2 s finite differences; the reference's Savitzky-Golay
                 smoothing is skipped): lon accel in (-4.05, 2.4), |v^2 kappa| < 4.89, |lon jerk| < 4.13,
                 |(lon jerk, lat jerk)| < 8.37, |yaw rate| < 0.95, |yaw accel| < 1.93, else 1; sticky: x 0.75 on
                 every decision after the first violation (comfort.py:224-265, 172-186)
     ttc         clamp((ttc - 0.95) / (3 - 0.95), 0, 1); ttc from constant-velocity propagation of the ego and every
                 valid agent in front (bearing within 150 deg, not in contact now) in 0.1 s steps to 3 s, 0 in an
                 at-fault collision; sticky: x 0.5 on every decision after the first ttc <= 0.95 (nuplan_ttc.py)
     overspeed   clamp(1 - (v - v_limit) / 2.23, 0, 1) (center_line.py:605-621)
  overspeed_sustained (ours): - W_OVER x clamp((v - limit - 3 km/h) / 2.23, 0, 1) once over limit + 3 km/h for 3 s
     (short passes above the limit stay cheap).
  slow (ours, 2026-11-26): - W_SLOW x clamp((v_ref - v) / v_ref, 0, 1), v_ref = SLOW_FRAC x limit, once below v_ref for
     SLOW_HOLD s, before the goal, unless following a moving vehicle (a queue).
  pass window (ours): a stopped object or a walker in the corridor within BLOCK_DIST m for BLOCK_WAIT s (not a queue:
     QUEUE_LAT / QUEUE_GAP, user 12-02) opens PASS_T s
     in which cross_lane scores Q_CROSS_PASS (0.9) instead of 0.4: pass a stopped bus through the oncoming lane.
  idle (ours, 12-02): - W_IDLE once stopped IDLE_HOLD s with the corridor clear (nothing within BLOCK_DIST), before the goal.
  avoid clearance (ours, 12-02): while avoiding / passing, centerline is free up to the object's side + ego half + AVOID_CLEAR.
  restart (ours, 2026-11-27): - W_RESTART once stopped for RESTART_HOLD s with a vehicle ahead (within BLOCK_DIST)
     that moves away (> RESTART_V) or stands farther than RESTART_GAP: close up / follow the queue.
  avoid (ours, 2026-11-27): a vehicle within AVOID_DIST in the body corridor but outside the projection's core band
     scores centerline 1 (steering around it costs nothing).
  The safety projection (vehicles reaching the ego's centre +-CORE_HALF; walkers on the road or heading to it, body
  + 0.3 m) is part of the env but costs nothing in the reward.

Background agents (A.1.2, 2.1.2): per episode 1:1 log replay / reactive (--reactive-frac 0.5): in reactive envs moving
vehicles drive their own logged path, tracking the log speed and position when free and IDM-braking (1 m min gap,
1.5 s headway) for the ego or another agent ahead; walkers and static objects replay. Front-vehicle braking (training
envs): a vehicle present at the start in the 3 m lateral corridor ahead of the ego is a candidate with p 0.03, each
decision a candidate triggers with p 0.05 and then brakes at -10 m/s^2 along its path until stopped, then returns to
its provider; ours: with p BRAKE_STAY a candidate instead pulls up at -2.5 m/s^2 and stays stopped for the episode
(BRAKE_CRAWL of those keep crawling at 5 km/h instead). Scene-consistent insertion (all envs): an agent absent at the start step is released when it is in the
log, the ego is within 5 m / 0.35 rad of its logged pose, and the agent overlaps neither the ego nor a visible agent.
Scene sampling (training): random start step in the first 7 s of the window, at the logged state (no noise); in
--rest-frac of the reactive envs the ego starts from rest there (ours: "stopped on a clear road -> go").
Evaluation: logged start, no braking, log replay (and optionally all-reactive).

Projection (the rule-based safety layer, part of the env, so PPO stays on the policy's own action):
acceleration capped by the stopping distance to the nearest object in the corridor along the route when time to
collision < 2 s. Curvature is not projected. Walkers count only on the drivable area or heading for the route, and get
the 1 m wider corridor only when heading for it (ours: walkers at the road edge held the ego at walking pace).
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "PlanT"), os.path.join(HERE, "..", "third_party", "policyflow")]  # vendored PolicyFlow

try:                                 # policyflow_torch.agents imports isaaclab.utils.configclass (a dataclass
    import isaaclab.utils  # noqa: F401  decorator); this env has no Isaac Lab -> a stand-in
except ImportError:
    import dataclasses
    import types
    _u = types.ModuleType("isaaclab.utils")
    _u.configclass = lambda c: dataclasses.dataclass(c) if not any(
        isinstance(v, (list, dict, set)) for v in vars(c).values()) else c
    sys.modules["isaaclab"] = types.ModuleType("isaaclab")
    sys.modules["isaaclab"].utils = _u
    sys.modules["isaaclab.utils"] = _u

from minisim.geometry import obb_overlap, wrap_angle  # noqa: E402
from minisim.obs import drivable_at, raster_at, raycast, route_frame, route_points  # noqa: E402
from minisim.config import ObsConfig  # noqa: E402
from minisim.env import VecEnv  # noqa: E402
from minisim.judges import logged_agents  # noqa: E402

EGO_SIZE = (3.63, 1.90)              # SNU robotaxi (CARLA vehicle.snu.zoox): length, width [m]; wheelbase 2.50 m


def use_ego_size(bank, size=EGO_SIZE):
    """The ego of every scenario becomes the robotaxi (the logs were driven by a ~4.9 m CARLA car; same centre path).
    Also the cruise convention (CRUISE_V): bank.cruise, and PlanT windows' speed-limit input + CRUISE_MARGIN (once)."""
    bank.ego_size[:] = torch.tensor(size, device=bank.ego_size.device)
    if not hasattr(bank, "cruise"):
        lim = bank.speed_limit
        snu = torch.tensor([is_snu(t) for t in bank.tokens], dtype=torch.bool, device=lim.device)
        bank.cruise = torch.where(snu, lim.clamp(max=CRUISE_V), lim)
        bank.speed_limit = torch.where(snu, lim, lim + CRUISE_MARGIN)
        bank.v_top = torch.where(snu, torch.full_like(lim, SPEED_CAP), V_MAX_FACTOR * lim)
    return bank


N_OBJ, N_ROUTE, N_RAY = 40, 20, 32
N_HIST = 5                           # past decisions in the history (1 s)
HIST_DIM = 3 * N_HIST + 2            # per decision (v [m/s], a / 8, kappa / curv_scale), time stopped [s], known flag
KEY_DIM = 4                          # BEV key: scenario index, x, y, yaw (the image is rendered from it, not stored)
CRITIC_DIM = 3 + 2 * N_ROUTE + N_RAY + 7 * N_OBJ + HIST_DIM
OBS_DIM = CRITIC_DIM + KEY_DIM
# privileged critic input (ours; env only, not in the actor): reactive flag, time left, goal distance + reached,
# sticky comfort / ttc flags, sustained-overspeed timer, the expert's logged position +1/2/3 s, and for the PRIV_AG
# nearest agents their position +1/2/3 s (log; IDM agents: along their path at the current speed) + valid + braking
PRIV_AG, PRIV_T = 16, (0.5, 1.0, 2.0, 3.0, 4.0)
Q_KEYS = ("cross_lane", "centerline", "curb", "comfort", "ttc", "overspeed")
PRIV_ROUTE = (25.0, 30.0, 40.0, 50.0, 60.0)        # critic route lookahead [m] past the actor's 21.5 m
# base 9 + current q terms + (progress vs expert, lateral offset, heading error, speed over limit) + expert future
# + route ahead (lateral, curvature) + per agent (future x, y, valid per PRIV_T; braking; reactive; vx, vy; length, width)
N_SOLID_RAY = 16                                  # critic: distance to a solid lane marking (the cross_lane term)
RAW_DIM = 9                                       # the reward's raw inputs: accel, lat accel, jerk, lat jerk, yaw rate,
                                                  # yaw accel, ttc, cross flag, near-curb flag -- see PlantEnv._quality
# base 9 + q terms + 4 + raw reward inputs 8 + goal (x, y, potential) 3 + solid-marking rays + expert future + route ahead + agents
PRIV_DIM = 9 + len(Q_KEYS) + 4 + RAW_DIM + 3 + N_SOLID_RAY + 2 * len(PRIV_T) + 2 * len(PRIV_ROUTE) + PRIV_AG * (3 * len(PRIV_T) + 6) \
    + 4 \
    + 3 + 1                                      # + slow / blocked / pass / restart timers (penalties, pass window)
                                                 # + task success state (12-06): progress ratio so far, the expert's
                                                 #   remaining share, contact so far (no bonus after any contact)
CRITIC_OBS_DIM = OBS_DIM + PRIV_DIM
# Deploy control chain (snu_taxi_actuation -> lower controller pedal map -> CARLA vehicle.snu.zoox), measured
# 2026-11-25 in CARLA (26 lane-following runs + launch tests, flat road): realized accel follows a first-order lag
# tau 0.1 s of the command clipped to [-6, 2.2] (throttle max 0.75 / brake max 0.6; per-decision error 0.12 m/s^2,
# vs 0.34 for the ideal kinematic step); from rest nothing moves for 0.25 s + the stop-hold brake until the speed
# reference passes 0.05 m/s (0.05 / a), then the launch surge gives the command at once (time to 0.2 m/s within
# 0.05 s for a = 0.2..2); curvature tracks at once with gain 0.965 below 6 m/s, 1.01 above.
# Not modelled: grade compensation error (+-0.2..0.4 m/s^2 on 4-15 deg slopes, sim is flat); the first launch of a
# fresh car (gear 0 -> 1: first motion 0.6 s at a = 2.2 .. 1.75 s at 0.5; restarts after a stop are as above).
# tau re-fit 2026-11-30 for map v3.3 (stiffer zoox suspension; carla_garage/measure_chain.py, 4 flat spots, 5 Hz steps,
# this discretization): best 0.07 (v2 0.08); per-decision speed error 0.034 vs 0.040 at tau 0.05 or 0.10.
# a_max 2.2 -> 3.2 on 2026-12-01: the team raised throttle_max 0.75 -> 1.0 (pedal_map_zoox.yaml, flat 1.0 = 3.0-3.2).
# Held steps from ~3.5 m/s: command 3.0 -> 3.1 within 0.3 s, command 8 saturates at 3.2; tau 0.07 still fits the steps
# (0.072 vs best 0.071 m/s per decision). Only +-3 bang-bang every 0.2 s lags more (an extra ~0.1 s; the jerk term
# keeps the policy away from that). Not modelled: grade_gain 0.78 feedforward (sim is flat).
# 2026-12-01 dynamics check (carla_garage/check_dynamics.py -> check_dynamics_fit.py, map v3.3, 1748 flat decisions):
# - a command <= hard_brake (-5) is the actuation's stop_request -> brake 1.0 -> -11 m/s^2, building with tau_hard
#   0.15 (fit to the onset -0.9, -3.3, -5.9, -8.3, -9.3 .. per 0.05 s);
#   the old clip at -6 under-predicted it by ~5 m/s^2 (one-step speed error 0.77 m/s, 2.9 m over 2 s)
# - the front wheels follow the steer command 0.05 s late at ~72 deg/s: a first-order curvature lag tau_k 0.05 s cuts
#   the one-step yaw error rms 0.29 -> 0.10 deg (a rate limit fits worse); speed gain 0.962 (2 m/s) .. 1.026 (10)
#   is within 0.003 deg of the two-step gain below
# Not modelled: the restart dead time varies 0.1-0.7 s in CARLA (the model's 0.27-0.35 s sits inside); at the rl
# v_max (limit x 1.2) the car coasts between ~9.6 and 10.1 (model: holds 10); low-speed (< 2 m/s) braking on 4-15 deg
# grades errs +-0.2 m/s per decision (grade feedforward fades below 2 m/s; sim is flat).
CHAIN = dict(a_min=-11.0, a_max=3.2, tau=0.07, launch_dead=0.25, hold_v=0.05, k_gain_slow=0.965, k_slow_v=6.0,
             hard_brake=-5.0, tau_hard=0.15, tau_k=0.05, fresh_k=0.79, grade_gain=0.78, ff_fade_v=2.0,
             a_launch_min=0.15)
# a_launch_min (12-06, CARLA eval of sim_v12 rl_00050: 170 / 204 TIMEOUT): with the eval's speed PI off
# (actuation_speed_kp / ki 0), a command below ~0.15 m/s^2 at rest gives a throttle too small to move the zoox at
# all (0.05 - 0.08 stood > 40 s; 0.2 launched in the 11-30 tests). minisim let it creep off after the dead time, so
# the policies learned to "barely press" at rest.
# Grade (12-06, user: minisim was flat, the campus is -26 .. +28 %): snu_taxi_actuation adds grade_gain x g sin(pitch)
# to the commanded accel before the pedal map (fading out below ff_fade_v), the pedal limits act on that sum, and
# gravity takes g sin(pitch) off what the car realizes: a = clip(a_cmd + ff, a_min, a_max) - g sin(pitch). Uphill a
# small command no longer moves the car (+19 %: a_cmd 0.3 -> -0.1 at rest, the eval's G8 creep), downhill braking is
# weaker. Pitch from the road height under the front / rear axle (tools/make_grade_map.py -> <town>_z.npy), SNU
# windows only; other towns stay flat. Rolling back is not modelled (v >= 0).
G_ACC, GRADE_CLIP = 9.81, 0.3
# Fresh spawn (12-04, from the 11-30 measure_launch.py numbers above): a car just spawned (gear 0 -> 1) first moves
# 4.2 / 1.75 / 0.95 / 0.75 / 0.6 s after a constant command a = 0.2 / 0.5 / 1 / 1.5 / 2.2; launch_dead + fresh_k / a
# fits all five within 0.1 s (a restart after a stop: launch_dead + hold_v / a). Every eval episode and every CARLA
# collection route starts that way; FRESH_P of the episodes that start at rest get it.
FRESH_P = 0.5
V_MAX_FACTOR = 1.2                   # launch, planner:=rl without speed_cap_mps: v_max = speed limit x 1.2 (PlanT windows)
SPEED_CAP = 11.11                    # snu_taxi_eval speed_cap_mps (40 km/h, every planner; wins over limit x 1.2):
                                     # actuation cuts accel to <= 0 at or above it (SNU windows)
STOP_V, STOP_CAP = 0.1, 10.0         # "stopped" below this speed [m/s]; time stopped capped [s]
BEV_PX, BEV_RES = 128, 0.5           # PlanT's BEV: 128 x 128 px at 0.5 m, ego at the centre, ahead = row 0
DEST_FAR = 100.0                     # the ego slot's constant (no destination input, see the docstring)
DECISION = 2                         # sim steps per decision: 5 Hz
# go signal (user 12-06): u = (accel, curvature, go). The BC labels are the logged motion, not the planner's command,
# so at rest (CARLA's launch delay: the expert's car does not move yet) the label is ~0 and BC commanded 0.01 - 0.03
# m/s^2 whether it should wait or go (probe_launch.py) - under the eval's 0.15 launch threshold it never left. The go
# channel learns the decision instead: at rest (v < CHAIN hold_v) go > 0 launches with at least A_LAUNCH (the sampling
# planner's +1.5 m/s^2), go <= 0 holds (accel <= 0); moving, go is ignored. Label: +1 if the expert moves within GO_AHEAD
# s, else -1. go_rule is the deploy contract (snu_taxi_rl_planner applies the same function to a 3-dim policy).
ACT_DIM, A_LAUNCH, GO_AHEAD = 3, 1.5, 1.0
# reward (DriveRL A.4; see the module doc)
W_GOALDIST = 1.0                     # goal-distance shaping, total over an episode that reaches its goal (ours)
W_GOAL, GOAL_RADIUS = 0.5, 1.5
OFFROAD_SCALE = 0.5                  # x the paper's off-road penalty (user, round 10)
D_LANE, CENTER_MIN = 1.75, 0.75      # centreline: half lane width [m], score at the lane edge
CURB_MARGIN = 0.7                    # curb: ego box grown by this on every side [m]
Q_CROSS = 0.4                        # cross-lane: touching a solid lane marking
CROSS_SHRINK = 0.25                   # m per side off the ego box for that test (calibration knob: the h5 markings are
                                     # 1-2 px = 0.5-1 m wide, so the raster over-reports touches; 0 = as specified)
OVERSPEED_TOL = 2.23                 # m/s (5 mph) above the limit -> score 0
# cruise speed (team decision 2026-12-01): 20 km/h under the deploy limit 30. One rule for every window: the speed-limit
# input is the cruise + CRUISE_MARGIN. SNU windows (snu_v4: limit 30, the expert cruises at 20): input as logged,
# cruise min(limit, CRUISE_V). PlanT windows (the expert drives at the limit, no cruise): cruise = the logged limit,
# input = limit + CRUISE_MARGIN (user). Overspeed is against the input limit, the slow penalty against the cruise
# (use_ego_size applies this to every loaded bank). The expert sets the pace (the goal is its logged position).
CRUISE_V, CRUISE_MARGIN = 20.0 / 3.6, 10.0 / 3.6


def v_top(bank, sc):
    """No positive accel at or above this speed (deploy actuation)."""
    return bank.v_top[sc] if hasattr(bank, "v_top") else V_MAX_FACTOR * bank.speed_limit[sc]


def target_speed(bank, sc):
    return bank.cruise[sc] if hasattr(bank, "cruise") else bank.speed_limit[sc].clamp(max=CRUISE_V)
# sustained overspeed (ours): an additive penalty once the ego has been over limit + OVER_MARGIN for OVER_HOLD s, so a
# short pass above the limit stays cheap; up to W_OVER per decision (the quality term pays at most 1/75 = 0.013)
OVER_MARGIN, OVER_HOLD, W_OVER = 3 / 3.6, 3.0, 0.02
# keep moving / pass stopped obstacles (ours, user 2026-11-26). Slow: below SLOW_FRAC x limit for SLOW_HOLD s costs up
# to W_SLOW per decision (before the goal), unless following a moving vehicle (a queue is fine). Pass: a stopped object
# or a walker in the corridor within BLOCK_DIST m for BLOCK_WAIT s opens PASS_T s in which touching a solid marking
# scores Q_CROSS_PASS instead of Q_CROSS: a short pass through the oncoming lane, after waiting a little.
SLOW_FRAC, SLOW_HOLD, W_SLOW = 0.5, 5.0, 0.01   # 12-06: back to the v10d values (3 s / 0.02 since 12-04)
BLOCK_DIST, BLOCK_V, BLOCK_WAIT, PASS_T, Q_CROSS_PASS = 30.0, 1.5, 2.0, 10.0, 0.9   # BLOCK_WAIT 3 -> 2 s (user 12-02); BLOCK_V 1.0 -> 1.5 (12-01): a
# 5 km/h crawler (BRAKE_CRAWL, team test 2) blocks the way like a stopped car instead of counting as a queue
# corridor lateral margin beyond body overlap (user 2026-11-27: a bus 2.84 m off the route, 0.29 m clear of the ego's
# body, counted as "ahead" with the old 0.3 m margin; vehicles now count only on real overlap, walkers keep 0.3 m)
CORR_MARGIN_VEH, CORR_MARGIN_PED = 0.0, 0.3
QUEUE_LAT, QUEUE_GAP = 0.3, 10.0       # a queue: stopped car within 0.3 m of the route centre (SNU queues: |lat| p50 0.10, p75 0.24 m) + another one <= 10 m ahead; any more offset = an obstacle to pass (user 12-02)
# safety projection (user 2026-11-27): brakes only for vehicles reaching the ego's central CORE_HALF band (a car that
# only clips the ego's side is the policy's to steer around); AVOID_DIST: a vehicle in the body corridor but not the
# core within this distance releases the centreline term, so moving sideways to clear it costs nothing
CORE_HALF, AVOID_DIST = 0.5, 20.0
# restart (user 2026-11-27, window 232: the ego sat 15 s behind a car that pulled away / stood 17 m ahead): stopped with
# a vehicle ahead within BLOCK_DIST that moves away (> RESTART_V) or stands farther than RESTART_GAP (queue not closed
# up), no walker in the way -> after RESTART_HOLD s, W_RESTART per decision (the slow penalty skips queues: "follow")
RESTART_V, RESTART_GAP, RESTART_HOLD, W_RESTART = 0.5, 8.0, 1.0, 0.01
# idle (user 12-02): stopped (< 0.3 m/s) with nothing in the corridor within BLOCK_DIST, before the goal, for IDLE_HOLD s:
# W_IDLE per decision (the policy stopped 20 m before a bus it could pass, and waited)
# lateral acceleration (ours, 12-04): v^2 |kappa| over LAT_A costs up to W_LAT per decision (full at LAT_A + 2). The
# eval's Bmat OFFROADs were left turns at 27-28 km/h, kappa 0.10-0.145 (6-8 m/s^2) cutting the corner; the comfort
# gate (4.89) only scales the small quality product.
LAT_A, W_LAT = 3.0, 0.0             # 12-06: off again (user: back to the v10d reward + a task-success reward)
IDLE_HOLD, W_IDLE = 2.0, 0.02       # 12-06: back to 0.02 (0.05 since 12-04)
# task success (ours, user 12-06): an episode that reaches the window end with no contact at all (collision flag,
# also hit while stopped) and no off-road gets W_TASK x clamp((progress_ratio - TASK_PR[0]) / (TASK_PR[1] -
# TASK_PR[0]), 0, 1) on its last step: full at >= 80 % of the expert's progress. 3.0 ~ the collision penalty at
# 5 m/s (4.4): RL (sim_v12, 12-05) had learned that stopping avoids the contact penalties and lost the goal.
W_TASK, TASK_PR = 3.0, (0.5, 0.8)
W_TASK_TOP = 1.0                    # user 12-06: + up to 1 more from 80 % to 100 % of the expert's progress
# avoid clearance (user 12-02): while steering around an object the centerline term is free only up to its side +
# half the ego + AVOID_CLEAR m; further out it scores as usual (RL swung up to 3 m out and got stuck on the far side)
AVOID_CLEAR = 0.5
COMFORT = dict(a_min=-4.05, a_max=2.4, lat=4.89, jerk=4.13, jerk_mag=8.37, yaw_rate=0.95, yaw_acc=1.93)
Q_COMFORT, STICKY_COMFORT = 0.5, 0.75
TTC_HORIZON, TTC_DT, TTC_MIN, STICKY_TTC = 3.0, 0.1, 0.95, 0.5
# background agents (DriveRL A.1.2, 2.1.2)
BRAKE_CAND, BRAKE_TRIG, BRAKE_DECEL, BRAKE_LAT = 0.06, 0.05, 10.0, 3.0   # cand 0.03 -> 0.06 (ours, with BRAKE_STAY)
# ours: a share BRAKE_STAY of the triggered candidates does not emergency-brake but pulls up gently (STAY_DECEL) and stays
# stopped (a bus at a stop, a breakdown): something to pass. The -10 m/s^2 brakes keep their old rate (0.06 x 0.5),
# so the policy is not taught more caution (user)
BRAKE_STAY, STAY_DECEL = 0.5, 2.5
# ours (12-01, team test scenario 2): a share BRAKE_CRAWL of the staying ones slows to CRAWL_V (5 km/h) and keeps going
BRAKE_CRAWL, CRAWL_V = 0.4, 1.4
INSERT_DIST, INSERT_YAW = 5.0, 0.35
INSERT_FAR_MIN, INSERT_FAR_T = 15.0, 3.0  # ours: also insert an agent this far from the ego [m] / [s x closing speed]
PLANT_CLASS = (1.0, 2.0, 3.0, 3.0)   # minisim type (vehicle, pedestrian, bicycle, static) -> PlanT class
RAY_SAMPLES = ObsConfig().ray_samples
RANGE, FRONT = 50.0, 2.0             # PlanT: objects inside x^2/FRONT^2 + y^2 <= RANGE^2 (x > 0), circle behind
OBJ_MAX_DIST = 64.0                  # and within this distance: the CARLA data saves boxes within 64 m (bb_save_radius),
                                     # the ellipse alone reaches 100 m ahead; deploy uses the same cut (team, 2026-11-30)
IDM = dict(a_max=2.0, b=3.0, headway=1.5, s_min=1.0, kp=1.0, kv=2.0, look=50.0)   # reactive agents


# ----------------------------------------------------------------------------- observation
def plant_obs(bank, sc, x, y, yaw, v, s, t, hist, agents=None):
    """(B, OBS_DIM) for env state tensors of shape (B,). ``hist`` (B, HIST_DIM); ``agents`` = (states, valid) if not
    the log at t. The BEV is not in the vector: its key (sc, x, y, yaw) is, and the policy renders the image."""
    _BEV["bank"] = bank                  # the key's scenario index refers to this bank
    dev = x.device
    B = x.shape[0]
    c, si = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    to_ego = lambda dx, dy: (dx * c + dy * si, -dx * si + dy * c)  # noqa: E731

    ego = torch.stack([v, bank.speed_limit[sc], torch.full_like(v, DEST_FAR)], 1)

    offs = 2.5 + torch.arange(N_ROUTE, device=dev, dtype=torch.float32)
    rx, ry = route_points(bank, sc, s[:, None] + offs[None])
    rx, ry = to_ego(rx - x[:, None], ry - y[:, None])
    route = torch.stack([rx, ry], -1).flatten(1)

    rays = raycast(bank, sc, x, y, yaw, N_RAY, RAY_SAMPLES)

    A = bank.agents.shape[1]
    ag, ok = agents if agents is not None else logged_agents(bank, sc, t)
    lx, ly = to_ego(ag[..., 0] - x[:, None], ag[..., 1] - y[:, None])
    ok = ok & (torch.where(lx > 0, (lx / FRONT) ** 2 + ly ** 2, lx ** 2 + ly ** 2) <= RANGE ** 2)
    ok = ok & (lx ** 2 + ly ** 2 <= OBJ_MAX_DIST ** 2)
    k = min(N_OBJ, A)
    idx = torch.where(ok, lx ** 2 + ly ** 2, torch.full_like(lx, float("inf"))).topk(k, largest=False).indices
    g = lambda z: torch.gather(z, 1, idx)  # noqa: E731
    cls = torch.as_tensor(PLANT_CLASS, device=dev)[bank.agents_type[sc]]
    size = bank.agents_size[sc]
    objs = torch.stack([g(cls), g(lx), g(ly), torch.rad2deg(wrap_angle(g(ag[..., 2]) - yaw[:, None])),
                        g(torch.hypot(ag[..., 3], ag[..., 4])) * 3.6, g(size[..., 1]), g(size[..., 0])], -1)
    objs = objs * g(ok)[..., None]                                    # unseen slots: class 0 = PlanT padding
    if k < N_OBJ:
        objs = torch.cat([objs, torch.zeros(B, N_OBJ - k, 7, device=dev)], 1)
    key = torch.stack([sc.float(), x, y, yaw], 1)
    return torch.cat([ego, route, rays, objs.flatten(1), hist, key], 1)


def split_obs(obs):
    """-> ego, route (B, N_ROUTE, 2), rays, objects (B, N_OBJ, 7), history (B, HIST_DIM), BEV key (B, KEY_DIM)."""
    i = 0
    out = []
    for n in (3, 2 * N_ROUTE, N_RAY, 7 * N_OBJ, HIST_DIM, KEY_DIM):
        out.append(obs[:, i:i + n])
        i += n
    ego, route, rays, objs, hist, key = out
    return ego, route.view(-1, N_ROUTE, 2), rays, objs.view(-1, N_OBJ, 7), hist, key


def bev_classes(bank, sc, x, y, yaw, chunk=256):
    """(B, BEV_PX, BEV_PX) uint8 PlanT BEV classes (0 none, 1 road, 2 sidewalk, 3 marking, 4 white broken) around
    the pose, from raster bits 3-5. Matches CARLA's bev_no_car_semantics PNGs (rot90 + centre crop as in PlanT's
    dataset.py) on 93-97 % of the pixels; the rest is the rebuilt ego pose vs CARLA's body pose."""
    dev = x.device
    r = torch.arange(BEV_PX, device=dev, dtype=torch.float32)
    lx = ((BEV_PX / 2 - 0.5 - r) * BEV_RES)[:, None].expand(BEV_PX, BEV_PX).reshape(1, -1)   # rows: ahead first
    ly = ((r - BEV_PX / 2 + 0.5) * BEV_RES)[None, :].expand(BEV_PX, BEV_PX).reshape(1, -1)   # cols: +y to the right
    out = []
    for a in range(0, x.shape[0], chunk):                # (chunk, 16384) int64 temporaries: bounded memory
        c, s_ = torch.cos(yaw[a:a + chunk])[:, None], torch.sin(yaw[a:a + chunk])[:, None]
        px = x[a:a + chunk, None] + lx * c - ly * s_
        py = y[a:a + chunk, None] + lx * s_ + ly * c
        out.append(((raster_at(bank, sc[a:a + chunk], px, py) >> 3) & 7).to(torch.uint8))
    return torch.cat(out).view(-1, BEV_PX, BEV_PX)


_BEV = {"bank": None}


def bev_from_key(key):
    """Default BEV source: render from the bank that made the observation. A deployment node replaces BEV_SOURCE
    with a renderer of its own map (same classes, size, resolution and orientation)."""
    return bev_classes(_BEV["bank"], key[:, 0].round().long(), key[:, 1], key[:, 2], key[:, 3])


BEV_SOURCE = bev_from_key


def solid_rays(bank, sc, x, y, yaw, n=N_SOLID_RAY):
    """(B, n) distance to the first solid lane marking (raster bit 2, the cross_lane term) along n rays, as raycast."""
    dev = x.device
    samples = torch.as_tensor(RAY_SAMPLES, dtype=torch.float32, device=dev)
    ang = yaw[:, None] + torch.arange(n, device=dev, dtype=torch.float32) * (2 * math.pi / n) - math.pi
    px = x[:, None, None] + samples * torch.cos(ang)[:, :, None]
    py = y[:, None, None] + samples * torch.sin(ang)[:, :, None]
    hit = drivable_at(bank, sc, px, py, bit=2)
    return torch.where(hit.any(-1), samples[hit.to(torch.uint8).argmax(-1)], samples[-1])


def h5_bank(town, h5_dir=None):
    """Deployment map: a one-scenario stand-in for a ScenarioBank holding the whole town from the BEV h5, in CARLA
    world coordinates (left-handed; ROS map = (x, -y), yaw -> -yaw, no offset on snu_eng_upper). The pixels are the
    ones the training windows were cut from (extract_carla.py: drivable = road | shoulder | parking; bits 3-5 the BEV
    classes as scenario.bev_classes paints them), so raycast(m, sc0, ...) and bev_classes(m, sc0, ...) with
    sc0 = zeros(B, long) give exactly the training rays / BEV. A deploy node:

        m = plantsim.h5_bank("snu_eng_upper")
        plantsim.BEV_SOURCE = lambda key: plantsim.bev_classes(m, key[:, 0].long() * 0, key[:, 1], key[:, 2], key[:, 3])
        rays = raycast(m, sc0, x, y, yaw, N_RAY, RAY_SAMPLES)          # key = [0, x, y, yaw], CARLA frame
    """
    import types
    import h5py
    from minisim.scenario import H5_DIR
    with h5py.File(os.path.join(h5_dir or H5_DIR, f"{town}.h5"), "r") as f:
        ppm, (ox, oy) = float(f.attrs["pixels_per_meter"]), f.attrs["world_offset_in_meters"]
        g = lambda k: f[k][:] > 0  # noqa: E731
        drv = g("road") | g("shoulder") | g("parking")
        c = np.zeros(drv.shape, np.uint8)
        for k, name in enumerate(("road", "sidewalk", "lane_marking_all", "lane_marking_white_broken"), 1):
            c[g(name)] = k
    t = lambda *v, dt=torch.float32: torch.tensor(v, dtype=dt)  # noqa: E731
    return types.SimpleNamespace(
        raster=torch.from_numpy((drv.astype(np.uint8) | (c << 3)).ravel()), raster_hw=t(drv.shape, dt=torch.long),
        raster_off=t(0, dt=torch.long), raster_idx=t(0, dt=torch.long), raster_origin=t((float(ox), float(oy))),
        raster_res=t(1.0 / ppm), route=torch.zeros(1, 1, 2))


def hist_update(hist, v0, v1, kappa_u, dt=DECISION * 0.1, accel_scale=8.0):
    """History after one decision (layout of hist_from_log): start speed v0, measured accel (v1 - v0) / dt, the
    commanded normalised curvature while moving; time stopped; known flag 1. Shared by PlantEnv and deploy nodes
    (deploy start at rest = zeros with the known flag 1, as RL's rest starts)."""
    a_n = ((v1 - v0) / dt / accel_scale).clamp(-1.0, 1.0)
    k_n = kappa_u * ((v0 + v1) > 2 * STOP_V).float()
    st = torch.where((v1 < STOP_V) & (v0 < STOP_V), hist[:, -2] + dt, torch.zeros_like(v0)).clamp(max=STOP_CAP)
    return torch.cat([v0[:, None], a_n[:, None], k_n[:, None], hist[:, :3 * (N_HIST - 1)],
                      st[:, None], torch.ones_like(st)[:, None]], 1)


BUS = (11.4, 3.2)   # deploy traffic: vehicle.snu.bus_55xx / gwanak02 / shuttle (carla_scene_params.yaml)


def snu_buses(bank, frac=2 / 3, margin=0.3, seed=0):
    """The deploy scene (carla_scene_params.yaml) is 2/3 buses, a quarter of the vehicles stopped in the lane; the SNU
    logs have none. Turns ``frac`` of the vehicles that stand still for the whole SNU window into BUS-sized boxes
    where the grown box (+ margin) never touches the logged ego (bank.ego_size) or another agent, so the logs stay
    collision-free. Returns how many."""
    from minisim.geometry import obb_overlap
    g = torch.Generator().manual_seed(seed)
    BL, BW = BUS[0] + margin, BUS[1] + margin
    n = 0
    for i, tok in enumerate(bank.tokens):
        if not is_snu(tok):
            continue
        ag, va = bank.agents[i], bank.agents_valid[i]                       # (A, T, 5), (A, T)
        spd = torch.hypot(ag[..., 3], ag[..., 4]).masked_fill(~va, 0.0).amax(1)
        draw = torch.rand(ag.shape[0], generator=g).to(ag.device) < frac
        e, (el, ew) = bank.ego_log[i], bank.ego_size[i]
        for j in ((bank.agents_type[i] == 0) & va.all(1) & (spd < 0.3) & draw).nonzero()[:, 0].tolist():
            x, y, h = ag[j, :, 0], ag[j, :, 1], ag[j, :, 2]
            if obb_overlap(x, y, h, BL, BW, e[:, 0], e[:, 1], e[:, 2], el, ew).any():
                continue
            hit = obb_overlap(x[None], y[None], h[None], BL, BW, ag[..., 0], ag[..., 1], ag[..., 2],
                              bank.agents_size[i, :, 0, None], bank.agents_size[i, :, 1, None]) & va
            hit[j] = False
            if hit.any():
                continue
            bank.agents_size[i, j] = torch.tensor(BUS, device=ag.device)
            n += 1
    return n


def stop_time_table(bank):
    """(S, T) time the logged ego has been stopped at each step [s] (0 while moving). Cached on the bank."""
    if getattr(bank, "_stop_t", None) is None:
        v = bank.ego_log[..., 3]
        st = torch.zeros_like(v)
        for t in range(1, v.shape[1]):
            st[:, t] = torch.where((v[:, t] < STOP_V) & (v[:, t - 1] < STOP_V), st[:, t - 1] + bank.cfg.dt, 0.0)
        bank._stop_t = st
    return bank._stop_t


def hist_from_log(bank, sc, t, cfg):
    """(B, HIST_DIM) history at logged step t: the N_HIST decisions before it (speed at their start, the expert's
    normalised action over them), newest first; before the window start: the start speed, zero action."""
    hs = []
    for k in range(1, N_HIST + 1):
        tk = t - k * DECISION
        ok = (tk >= 0).float()[:, None]
        v = bank.ego_log[sc, tk.clamp(min=0), 3] * ok[:, 0] + bank.ego_log[sc, 0, 3] * (1 - ok[:, 0])
        hs.append(torch.cat([v[:, None], expert_u(bank, sc, tk.clamp(min=0), cfg) * ok], 1))
    st = stop_time_table(bank)[sc, t.clamp(max=bank.T - 1)].clamp(max=STOP_CAP)
    return torch.cat([torch.stack(hs, 1).flatten(1), st[:, None], torch.ones_like(st)[:, None]], 1)


# ----------------------------------------------------------------------------- policy
def plant_cfg(overrides=()):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=os.path.join(HERE, "..", "PlanT", "config"), version_base=None):
        return compose(config_name="config", overrides=["model=PlanTFlow", "model.training.input_bev=False",
                                                        *overrides])


class SimPlanTCondition(nn.Module):
    """Flat observation -> condition embedding, through PlanT's transformer (see module doc for the token map)."""

    def __init__(self, cfg, cond_dim=256):
        super().__init__()
        from model import HFLM, SPEED_LIMIT_SCALE
        self.v_scale = SPEED_LIMIT_SCALE
        self.enc = HFLM(cfg.model.network, cfg)
        self.enc.wp_generator = self.enc.path_generator = self.enc.heads = None   # planning / forecast heads unused
        E = self.enc.n_embd
        import timm                                            # PlanT's BEV encoder (weights from the checkpoint)
        self.enc.bev_encoder = timm.create_model("resnet18", pretrained=False, num_classes=E)
        from plant_variables import PlanTVariables
        self.register_buffer("bev_colors", torch.tensor(PlanTVariables.bev_colors, dtype=torch.float32))
        self.ego_speed_emb = nn.Linear(1, E)
        self.hist_emb = nn.Linear(HIST_DIM, E)                 # added to the speed token
        self.register_buffer("hist_scale", torch.tensor([15.0, 1.0, 1.0] * N_HIST + [STOP_CAP, 1.0]))
        for m in (self.ego_speed_emb, self.hist_emb):   # zero: a loaded checkpoint starts unchanged
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        n_plan = self.enc.wp_token.shape[0]
        self.proj = nn.Linear(n_plan * E, cond_dim)

    def train(self, mode=True):
        super().train(mode)
        self.enc.bev_encoder.eval()        # BatchNorm on its pretrained statistics: rollout and update see one net
        return self

    def forward(self, obs):
        enc = self.enc
        ego, route, rays, objs, hist, key = split_obs(obs)
        B, E = obs.shape[0], enc.n_embd
        cls = objs[..., 0].long()
        emb = None
        for i in range(len(enc.tok_emb)):
            m = cls == i
            if m.any():
                e = enc.tok_emb[i](objs[m][:, 1:])
                if emb is None:                                    # dtype of the layer output (bf16 under autocast)
                    emb = torch.zeros(B, N_OBJ, E, device=obs.device, dtype=e.dtype)
                emb[m] = e
        speed = enc.speed_emb(ego[:, 1:2] / self.v_scale) + self.ego_speed_emb(ego[:, 0:1] / self.v_scale) \
            + self.hist_emb(hist / self.hist_scale)
        rt = enc.route_emb(route.flatten(1))
        with torch.no_grad():
            img = self.bev_colors[BEV_SOURCE(key).long()].permute(0, 3, 1, 2)   # (B, 3, 128, 128) as PlanT feeds it
        bev = enc.bev_encoder(img.to(speed.dtype) if speed.dtype != torch.float32 else img)
        wp = enc.wp_token.expand(B, *enc.wp_token.shape)
        x = torch.cat([wp, bev[:, None], speed[:, None], rt[:, None], emb], 1)
        if enc.config_net.get("use_dropout", False):
            x = enc.drop(x)
        h = enc.model(inputs_embeds=x).last_hidden_state
        return self.proj(h[:, :wp.shape[1]].flatten(1))


def make_actor(device="cpu", init_ckpt="", std_init=0.1, sample_steps=10, dim=None):
    """PolicyFlow ContinuousNormalizingFlow over u (dim,), condition = SimPlanTCondition. ``init_ckpt``: a PlanT-Flow
    Lightning checkpoint (encoder + proj are taken; the old 56-dim flow head is not) or a plantsim checkpoint.
    ``dim``: None = the checkpoint's (ACT_DIM for a fresh head); 3 from a 2-dim checkpoint adds the go channel with
    zero weights (the flow starts as before, go = 0)."""
    from policyflow_torch.modules import ContinuousNormalizingFlow, FlowMlp
    cfg = plant_cfg()
    f = cfg.model.flow
    sd = torch.load(init_ckpt, map_location="cpu", weights_only=False) if init_ckpt else {}
    ck_dim = sd["actor"]["flow.mlp._layers.6.bias"].shape[0] if "actor" in sd else None
    dim = dim or ck_dim or ACT_DIM
    flow = FlowMlp(dim, emb_dim=f.cond_dim, activations=list(f.activations), hidden_dims=list(f.hidden_dims))
    actor = ContinuousNormalizingFlow(dim, nn_flow=flow, nn_condition=SimPlanTCondition(cfg, f.cond_dim),
                                      sample_steps=sample_steps, interpolation_type="rectified_flow", device=device)
    with torch.no_grad():
        actor.model["variance"]._log_std.fill_(math.log(std_init))
    if init_ckpt:
        if "actor" in sd:                                       # ours
            a = dict(sd["actor"])
            if ck_dim < dim:                                    # add the go channel: zero in, zero out
                w0, w6, b6 = a["flow.mlp._layers.0.weight"], a["flow.mlp._layers.6.weight"], a["flow.mlp._layers.6.bias"]
                z = dim - ck_dim
                a["flow.mlp._layers.0.weight"] = torch.cat([w0[:, :ck_dim], w0.new_zeros(w0.shape[0], z), w0[:, ck_dim:]], 1)
                a["flow.mlp._layers.6.weight"] = torch.cat([w6, w6.new_zeros(z, w6.shape[1])])
                a["flow.mlp._layers.6.bias"] = torch.cat([b6, b6.new_zeros(z)])
                ls = a["variance._log_std"]
                a["variance._log_std"] = torch.cat([ls, ls.new_full((z,), math.log(std_init))])
            w, b = a.pop("condition.dest_emb.weight", None), a.pop("condition.dest_emb.bias", None)
            if w is not None:     # before 2026-12-01: dest_emb of the constant 1 (DEST_FAR / DEST_FAR) -> route_emb's bias
                a["condition.enc.route_emb.bias"] = a["condition.enc.route_emb.bias"] + w[:, 0] + b
            actor.model.load_state_dict(a)
        else:                                                   # PlanT-Flow Lightning
            sd = {k[len("model.condition."):]: w for k, w in sd["state_dict"].items()
                  if k.startswith("model.condition.")
                  and ".enc.heads." not in k and not k.startswith("model.condition.stop")}
            miss, unexp = actor.model["condition"].load_state_dict(sd, strict=False)
            new = {"ego_speed_emb.weight", "ego_speed_emb.bias",
                   "hist_emb.weight", "hist_emb.bias", "bev_colors", "hist_scale"}
            assert set(miss) <= new and not unexp, (miss, unexp)
        actor.update()                                          # model_last <- model
        actor.model_ema.load_state_dict(actor.model.state_dict())
    return actor


def obs_scale():
    """Fixed per-dimension scale of the observation (ego 15 m/s, 100 m; route 20 m; rays 30 m; objects: class 3,
    position 50 m, yaw 180 deg, speed 50 km/h, size 5 m)."""
    obj = torch.tensor([3.0, 50.0, 50.0, 180.0, 50.0, 5.0, 5.0])
    return torch.cat([torch.tensor([15.0, 15.0, DEST_FAR]), torch.full((2 * N_ROUTE,), 20.0),
                      torch.full((N_RAY,), 30.0), obj.repeat(N_OBJ),
                      torch.tensor([15.0, 1.0, 1.0] * N_HIST + [STOP_CAP, 1.0])])


class Critic(nn.Module):
    """Value net on [fixed-scaled observation, frozen-ResNet BEV feature -> 64, privileged state]. Not running
    normalisation: the far object slots are ~always empty (std ~ 0), so an object appearing there was blown up by
    the normaliser and the value loss exploded (scaled loss 0.005 -> 0.3 in 3 updates, i.e. MSE ~3000 on returns
    of order 1). The ResNet is a frozen copy of the actor's (BC-trained) BEV encoder."""

    def __init__(self, bev_encoder=None):
        super().__init__()
        import copy
        import timm
        from policyflow_torch.modules import Network
        from plant_variables import PlanTVariables
        self.register_buffer("scale", obs_scale())
        self.register_buffer("bev_colors", torch.tensor(PlanTVariables.bev_colors, dtype=torch.float32))
        self.bev = copy.deepcopy(bev_encoder) if bev_encoder is not None else \
            timm.create_model("resnet18", pretrained=False, num_classes=512)
        for p_ in self.bev.parameters():
            p_.requires_grad_(False)
        self.bev_proj = nn.Linear(self.bev.num_classes, 64)
        self.net = Network(CRITIC_DIM + 64 + PRIV_DIM, 1, ["elu", "elu", "elu", "linear"], [512, 256, 128],
                           input_normalization=False)

    def train(self, mode=True):
        super().train(mode)
        self.bev.eval()
        return self

    def forward(self, obs, hidden_state=None):
        key = obs[:, CRITIC_DIM:OBS_DIM]                   # the BEV key (scenario index, pose) is not a feature
        with torch.no_grad():                              # ponytail: the actor renders + encodes the same image;
            f = self.bev(self.bev_colors[BEV_SOURCE(key).long()].permute(0, 3, 1, 2))   # share it if time matters
            f = nn.functional.layer_norm(f, f.shape[-1:])                # raw ResNet output is ~1e6 (the actor's transformer
                                                               # LayerNorms its token; an MLP critic diverged on it)
        return self.net(torch.cat([obs[:, :CRITIC_DIM] / self.scale, self.bev_proj(f), obs[:, OBS_DIM:]], 1))


def make_critic(device="cpu", actor=None):
    """``actor``: take its (BC-trained) BEV encoder, frozen."""
    enc = actor.model["condition"].enc.bev_encoder if actor is not None else None
    return Critic(enc).to(device)


# ----------------------------------------------------------------------------- reward terms (DriveRL A.4)
COLL_MULT = 1.0                      # train_rl --collision-scale (12-07)


def collision_penalty(v):
    """Any new collision (ours): twice the off-road penalty at the same speed, so a contact is always clearly worse than
    leaving the road to avoid it (-2 at rest, -6.6 at 10 m/s); x COLL_MULT."""
    return COLL_MULT * 2.0 * offroad_penalty(v)


def offroad_penalty(v):
    """OFFROAD_SCALE x paper's -2 x speed scale 1 + 5 tanh(2 clamp(v / 40, 0, 1)) (off_road.py:211-217): -1 at rest,
    -3.3 at 10 m/s. Halved (user, round 10) so that 2x it for collisions does not outweigh the progress reward."""
    return OFFROAD_SCALE * -2.0 * (1.0 + 5.0 * torch.tanh(2.0 * (v / 40.0).clamp(0.0, 1.0)))


def sticky(score, flag, bad_now, mult):
    """DriveRL's sticky penalty: once ``flag`` is set (a violation on an EARLIER decision of the episode), every
    later score is multiplied by ``mult``. Returns (score this decision, updated flag)."""
    return score * torch.where(flag, torch.full_like(score, mult), torch.ones_like(score)), flag | bad_now


def comfort_ok(a, lat, jerk, lat_jerk, yaw_rate, yaw_acc):
    """comfort.py:224-265 gates (nuPlan's ego comfort). NaN derivatives (first decision of an episode) pass."""
    z = lambda q: torch.nan_to_num(q, nan=0.0)  # noqa: E731
    jerk, lat_jerk, yaw_acc = z(jerk), z(lat_jerk), z(yaw_acc)
    return ((a > COMFORT["a_min"]) & (a < COMFORT["a_max"]) & (lat.abs() < COMFORT["lat"])
            & (jerk.abs() < COMFORT["jerk"]) & (torch.hypot(jerk, lat_jerk) < COMFORT["jerk_mag"])
            & (yaw_rate.abs() < COMFORT["yaw_rate"]) & (yaw_acc.abs() < COMFORT["yaw_acc"]))


def box_points(x, y, yaw, length, width, nl, nw, edge_only):
    """(B, P, 2) points on an nl x nw grid over an oriented box (its perimeter only with ``edge_only``)."""
    fl = torch.linspace(-0.5, 0.5, nl, device=x.device)
    fw = torch.linspace(-0.5, 0.5, nw, device=x.device)
    gl, gw = torch.meshgrid(fl, fw, indexing="ij")
    keep = ((gl.abs() == 0.5) | (gw.abs() == 0.5)) if edge_only else torch.ones_like(gl, dtype=torch.bool)
    gl, gw = gl[keep], gw[keep]
    px, py = gl[None] * length[:, None], gw[None] * width[:, None]
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    return x[:, None] + c * px - s * py, y[:, None] + s * px + c * py


def time_to_collision(env, ag, av, fault_now):
    """nuplan_ttc.py: ego (v along its heading) and every valid agent (its vx, vy) at constant velocity, 0.1 s steps
    up to 3 s; ttc = first overlap. Agents behind the ego (cos bearing < cos 150 deg) and agents in contact now are
    ignored; 0 when the ego is in an at-fault collision now; inf when nothing overlaps within 3 s."""
    b, sc = env.bank, env.sc
    ts = torch.arange(1, round(TTC_HORIZON / TTC_DT) + 1, device=env.device, dtype=torch.float32) * TTC_DT
    c, s = torch.cos(env.yaw), torch.sin(env.yaw)
    el, ew = b.ego_size[sc, 0][:, None], b.ego_size[sc, 1][:, None]
    al, aw = b.agents_size[sc, :, 0], b.agents_size[sc, :, 1]
    dx, dy = ag[..., 0] - env.x[:, None], ag[..., 1] - env.y[:, None]
    front = dx * c[:, None] + dy * s[:, None] >= math.cos(math.radians(150.0)) * torch.hypot(dx, dy)
    now = obb_overlap(env.x[:, None], env.y[:, None], env.yaw[:, None], el, ew,
                      ag[..., 0], ag[..., 1], ag[..., 2], al, aw)
    cand = av & front & ~now                                                         # (B, A)
    T3 = lambda q: q[:, None, None]  # noqa: E731   (B,) -> (B, 1, 1)
    ex, ey = T3(env.x) + T3(env.v * c) * ts, T3(env.y) + T3(env.v * s) * ts         # (B, 1, K)
    ax = ag[..., 0, None] + ag[..., 3, None] * ts                                    # (B, A, K)
    ay = ag[..., 1, None] + ag[..., 4, None] * ts
    ov = obb_overlap(ex, ey, T3(env.yaw), el[..., None], ew[..., None],
                     ax, ay, ag[..., 2, None], al[..., None], aw[..., None]) & cand[..., None]
    hit = ov.any(1)                                                                  # (B, K)
    ttc = torch.where(hit.any(1), ts[hit.float().argmax(1)], torch.full_like(env.v, float("inf")))
    return torch.where(fault_now, torch.zeros_like(ttc), ttc)


# ----------------------------------------------------------------------------- reactive agents (IDM on log paths)
def _idm_tables(bank):
    """Per agent: arclength along its own logged path (non-decreasing), speed, and positions / yaw with invalid
    frames filled from the nearest valid one (path lookups never land on the zeros of absent frames). Cached."""
    if getattr(bank, "_idm", None) is not None:
        return bank._idm
    ag, va = bank.agents, bank.agents_valid                       # (S, A, T, 5), (S, A, T)
    T = ag.shape[2]
    pos, yaw = ag[..., :2].clone(), ag[..., 2].clone()
    for rng in (range(1, T), range(T - 2, -1, -1)):               # forward then backward fill
        ok = va.clone()
        for t in rng:
            src = t - 1 if rng.step > 0 else t + 1
            fill = ~ok[..., t] & ok[..., src]
            pos[..., t, :] = torch.where(fill[..., None], pos[..., src, :], pos[..., t, :])
            yaw[..., t] = torch.where(fill, yaw[..., src], yaw[..., t])
            ok[..., t] |= fill
    # no validity mask: S must keep growing across log gaps, or an agent that re-appears is placed back at its pre-gap position
    step = torch.linalg.norm(pos[..., 1:, :] - pos[..., :-1, :], dim=-1)
    S = torch.cat([torch.zeros_like(step[..., :1]), step.cumsum(-1)], -1)
    S = torch.cummax(S, -1).values.contiguous()
    v = torch.hypot(ag[..., 3], ag[..., 4]) * va
    movable = (bank.agents_type == 0) & (v.amax(-1) > 0.5)        # vehicles that move in the log
    # an agent that never moves in the log (parked car, bus at a stop) is a leader for agent j only if j's logged path
    # runs into it (user 12-02: IDM cars stopped behind a curb bus they drove past in the log, a fake queue)
    static = va.any(-1) & (v.amax(-1) <= 0.5)
    hits = torch.zeros(ag.shape[0], ag.shape[1], ag.shape[1], dtype=torch.bool, device=ag.device)
    L, W = bank.agents_size[..., 0], bank.agents_size[..., 1]
    for a in range(0, ag.shape[0], 32):                           # chunks: (s, j, c, T)
        sl = slice(a, a + 32)
        cx, cy, cyaw = pos[sl, :, 0, 0], pos[sl, :, 0, 1], yaw[sl, :, 0]     # static: any frame
        dx = pos[sl, :, None, :, 0] - cx[:, None, :, None]
        dy = pos[sl, :, None, :, 1] - cy[:, None, :, None]
        c, si = torch.cos(cyaw)[:, None, :, None], torch.sin(cyaw)[:, None, :, None]
        lx, ly = dx * c + dy * si, -dx * si + dy * c
        over = (lx.abs() < ((L[sl, :, None] + L[sl, None, :]) / 2)[..., None]) & \
            (ly.abs() < ((W[sl, :, None] + W[sl, None, :]) / 2 - 0.1)[..., None]) & va[sl, :, None, :]
        hits[sl] = over.any(-1)
    bank._idm = dict(S=S, v=v, pos=pos, yaw=yaw, movable=movable, static=static, hits=hits)
    return bank._idm


def _path_lookup(tab, sc, s):
    """Position and heading at arclength s (B, A) along each agent's logged path."""
    S = tab["S"][sc]                                               # (B, A, T)
    T = S.shape[-1]
    i1 = torch.searchsorted(S, s[..., None]).clamp(1, T - 1)
    i0 = i1 - 1
    s0, s1 = S.gather(-1, i0)[..., 0], S.gather(-1, i1)[..., 0]
    w = ((s - s0) / (s1 - s0).clamp(min=1e-6)).clamp(0.0, 1.0)
    P = tab["pos"][sc]
    p0 = P.gather(2, i0[..., None].expand(-1, -1, -1, 2))[..., 0, :]
    p1 = P.gather(2, i1[..., None].expand(-1, -1, -1, 2))[..., 0, :]
    Y = tab["yaw"][sc]
    y0, y1 = Y.gather(-1, i0)[..., 0], Y.gather(-1, i1)[..., 0]
    return p0 + w[..., None] * (p1 - p0), y0 + w * wrap_angle(y1 - y0)


class PlantEnv(VecEnv):
    """minisim VecEnv at 5 Hz with PlanT observations, DriveRL's reward, the action projection, scene-consistent
    insertion, and (training) random starts, reactive agents and front-vehicle braking. PolicyFlow interface:
    reset() -> (obs_dict, info), step(u) -> (obs_dict, r (N,), terminated (N,), info) with info["time_outs"] (N,)
    for the window end (bootstrapped), info["episodes"]."""

    def __init__(self, bank, cfg, num_envs, seed=0, project=True, randomize=False, reactive_frac=0.0, max_start=70,
                 front_brake=None, rest_frac=0.0, chain=False):
        self.project, self.rest_frac, self.chain = project, rest_frac, chain
        self.randomize, self.reactive_frac, self.max_start = randomize, reactive_frac, max_start
        self.front_brake = randomize if front_brake is None else front_brake    # training diversity, not in eval
        super().__init__(bank, cfg, num_envs=num_envs, auto_reset=False, scenario_ids=None, seed=seed)
        self.H = (bank.T - 1) / DECISION
        n, dev = num_envs, self.device
        A = bank.agents.shape[1]
        f, nb = (lambda: torch.zeros(n, device=dev)), (lambda *s: torch.zeros(n, *s, dtype=torch.bool, device=dev))
        self.goal, self.goal_xy = nb(), torch.zeros(n, 2, device=dev)
        self.goal_s, self.goal_d0, self.phi = f(), f(), f()   # goal arclength on the route, start distance, potential
        self.interv, self.ret = f(), f()                      # our reward (VecEnv's "return" is minisim's)
        self.t_start = torch.zeros(n, dtype=torch.long, device=dev)
        self.reactive = nb()
        self.comf_bad, self.ttc_bad = nb(), nb()               # sticky flags
        self.prev = {k: torch.full((n,), float("nan"), device=dev) for k in ("a", "lat", "yaw_rate")}
        self.hist = torch.zeros(n, HIST_DIM, device=dev)     # layout of hist_from_log
        self.over_t = f()                                     # time over limit + OVER_MARGIN [s]
        self.a_real, self.launch_t = f(), f()                 # deploy chain: realized accel, time waiting at rest
        self.fresh = torch.zeros(num_envs, dtype=torch.bool, device=self.device)   # fresh-spawn launch pending
        self.k_real = f()                                     # deploy chain: realized curvature (normalised)
        self.u_a_min = CHAIN["a_min"] / cfg.action.accel_scale if chain else -1.0   # full brake -11 < the -8 action
        self.slow_t, self.block_t, self.pass_t = f(), f(), f()  # slow penalty / blocked / pass window timers [s]
        self.restart_t = f()                                  # stopped while the queue ahead moves / is far [s]
        self.idle_t, self.allow_lat = f(), f()                # stopped on a clear road [s]; free |lat| while avoiding [m]
        self.avoid = torch.zeros(n, dtype=torch.bool, device=dev)   # set by _pass_state each decision
        self.released, self.brk_cand, self.brk_on, self.brk_stay = nb(A), nb(A), nb(A), nb(A)
        self.brk_crawl = nb(A)
        self.idm_s, self.idm_v = torch.zeros(n, A, device=dev), torch.zeros(n, A, device=dev)
        self.tab = _idm_tables(bank) if (reactive_frac > 0 or self.front_brake) else None
        # "+cross" / "+onc" / "+busgo" / "+xcar" hard scenes (make_hard_scenes): the crossing car, the oncoming car over the
        # centre line and the departing bus must not yield -> always log replay
        self.log_only = torch.tensor([any(k in t for k in ("+cross", "+onc", "+busgo", "+xcar")) for t in bank.tokens], dtype=torch.bool, device=dev)
        self.rng = torch.Generator(device="cpu").manual_seed(seed + 7)
        self.last_q = {}
        self._place(torch.arange(n, device=dev), self.sc.clone())

    # --- placement: start step, goal, reactive flag, braking candidates, insertion mask
    def _place(self, env_idx, sc):
        super()._place(env_idx, sc)
        if not hasattr(self, "rng"):                          # VecEnv.__init__ places before our buffers exist
            return
        if getattr(self, "guide", None) is not None:          # expert guide (expert_guide.py): new routes
            self.guide.reset(self, env_idx)
        b, k, dev = self.bank, int(env_idx.numel()), self.device
        rand = lambda *s: torch.rand(*s, generator=self.rng).to(dev)  # noqa: E731
        t0 = torch.zeros(k, dtype=torch.long, device=dev)
        if self.randomize:                                    # scene sampling: start in the first 7 s, no noise
            t0 = torch.randint(0, self.max_start + 1, (k,), generator=self.rng).to(dev)
            L = b.ego_log[sc, t0]
            self.t[env_idx] = t0
            self.x[env_idx], self.y[env_idx], self.yaw[env_idx], self.v[env_idx] = L.unbind(-1)
            self.s[env_idx] = self.s0[env_idx] = b.ego_s[sc, t0]
            self.lat[env_idx] = b.ego_lat[sc, t0]
        self.t_start[env_idx] = t0
        # goal (A.3): the expert's logged position at tau in (t0, T-1], P(tau) ~ tau - t0 + 1
        tau = torch.arange(b.T, device=dev)[None]
        w = ((tau - t0[:, None] + 1) * (tau > t0[:, None])).float()
        tg = torch.multinomial(w.cpu(), 1, generator=self.rng)[:, 0].to(dev)
        self.goal_xy[env_idx] = b.ego_log[sc, tg, :2]
        self.goal_s[env_idx] = b.ego_s[sc, tg]
        self.goal_d0[env_idx] = (b.ego_s[sc, tg] - self.s[env_idx]).clamp(min=5.0)
        self.phi[env_idx] = -((self.goal_s[env_idx] - self.s[env_idx]).clamp(min=0.0) / self.goal_d0[env_idx])
        self.goal[env_idx] = False
        self.interv[env_idx] = 0.0
        self.ret[env_idx] = 0.0
        self.comf_bad[env_idx] = False
        self.ttc_bad[env_idx] = False
        for v in self.prev.values():
            v[env_idx] = float("nan")
        self.reactive[env_idx] = (rand(k) < self.reactive_frac) & ~self.log_only[sc]
        self.hist[env_idx] = hist_from_log(b, sc, t0, self.cfg)
        self.over_t[env_idx] = 0.0
        u0 = expert_u(b, sc, t0, self.cfg)
        self.a_real[env_idx] = (u0[:, 0] * self.cfg.action.accel_scale).clamp(CHAIN["a_min"], CHAIN["a_max"])
        self.k_real[env_idx] = u0[:, 1]
        self.launch_t[env_idx] = 0.0
        self.slow_t[env_idx], self.block_t[env_idx], self.pass_t[env_idx] = 0.0, 0.0, 0.0
        self.restart_t[env_idx] = 0.0
        self.idle_t[env_idx], self.allow_lat[env_idx] = 0.0, 0.0
        for v_ in self.last_q.values():                       # the critic's q terms: fresh episode
            v_[env_idx] = 1.0
        if hasattr(self, "last_raw"):
            self.last_raw[env_idx] = 0.0
        if self.randomize and self.rest_frac > 0:            # ours: start from rest at the logged pose (reactive envs
            rest = self.reactive[env_idx] & (rand(k) < self.rest_frac)   # only: a replayed follower would ram us)
            ri = env_idx[rest]
            self.v[ri] = 0.0
            self.a_real[ri] = 0.0
            h = torch.zeros(len(ri), HIST_DIM, device=dev)
            h[:, -2] = rand(len(ri)) * 5.0                    # stopped for 0-5 s already
            h[:, -1] = 1.0
            self.hist[ri] = h
        self.fresh[env_idx] = (self.v[env_idx] < CHAIN["hold_v"]) & (rand(k) < FRESH_P)
        A = b.agents.shape[1]
        ar = torch.arange(A, device=dev)[None]
        present = b.agents_valid[sc[:, None], ar, t0[:, None]]              # (k, A)
        self.released[env_idx] = present                                      # the rest waits for insertion
        self.brk_on[env_idx] = False
        self.brk_stay[env_idx] = False
        self.brk_crawl[env_idx] = False
        self.brk_cand[env_idx] = False
        if self.tab is not None:
            self.idm_s[env_idx] = self.tab["S"][sc[:, None], ar, t0[:, None]]
            self.idm_v[env_idx] = self.tab["v"][sc[:, None], ar, t0[:, None]]
        if self.front_brake:                                  # vehicles in a 3 m corridor ahead of the ego
            ag = b.agents[sc[:, None], ar, t0[:, None]]
            c, s = torch.cos(self.yaw[env_idx])[:, None], torch.sin(self.yaw[env_idx])[:, None]
            dx, dy = ag[..., 0] - self.x[env_idx, None], ag[..., 1] - self.y[env_idx, None]
            lx, ly = dx * c + dy * s, -dx * s + dy * c
            ahead = present & (b.agents_type[sc] == 0) & (lx > 0) & (ly.abs() < BRAKE_LAT)
            self.brk_cand[env_idx] = ahead & (rand(k, A) < BRAKE_CAND)

    # --- agents: log, IDM on their own logged paths (reactive envs), braking override; insertion gate
    def _live_mask(self):
        """Agents driven by (idm_s, idm_v) along their logged path instead of the log."""
        return (self.reactive[:, None] & self.tab["movable"][self.sc]) | self.brk_on

    def agent_state(self):
        ag, av = logged_agents(self.bank, self.sc, self.t)
        if not hasattr(self, "released"):
            return ag, av
        av = av & self.released
        if self.tab is None:
            return ag, av
        m = self._live_mask()
        if not bool(m.any()):
            return ag, av
        p, yaw = _path_lookup(self.tab, self.sc, self.idm_s)
        live = torch.stack([p[..., 0], p[..., 1], yaw, self.idm_v * torch.cos(yaw), self.idm_v * torch.sin(yaw)], -1)
        return torch.where(m[..., None], live, ag), av

    def _release(self):
        """Scene-consistent insertion (2.1.2): an agent absent at the start step is made valid at the first step
        where it is in the log, the ego is within 5 m / 0.35 rad of its logged pose, and the agent's box overlaps
        neither the ego nor a visible agent. (Two agents released on the same step are not tested against each
        other: logged agents do not overlap.)
        Ours: an agent far enough from the ego -- distance > max(INSERT_FAR_MIN, INSERT_FAR_T x (ego + agent speed))
        -- is inserted even when the ego is off its logged pose. Agents appear late mostly because the log only keeps
        objects in range of the expert; holding them until the ego matches the log hid e.g. a parked car in the
        ego's lane until the ego was 4 m from it (win258)."""
        b, sc, t = self.bank, self.sc, self.t
        lg, lv = logged_agents(b, sc, t)
        new = lv & ~self.released
        if not bool(new.any()):
            return
        L = b.ego_log[sc, t.clamp(max=b.T - 1)]
        near = (torch.hypot(self.x - L[:, 0], self.y - L[:, 1]) < INSERT_DIST) & \
            (wrap_angle(self.yaw - L[:, 2]).abs() < INSERT_YAW)
        far = torch.hypot(lg[..., 0] - self.x[:, None], lg[..., 1] - self.y[:, None]) > \
            (INSERT_FAR_T * (self.v[:, None] + torch.hypot(lg[..., 3], lg[..., 4]))).clamp(min=INSERT_FAR_MIN)
        new &= near[:, None] | far
        if not bool(new.any()):
            return
        ag, av = self.agent_state()
        al, aw = b.agents_size[sc, :, 0], b.agents_size[sc, :, 1]
        I, J = (lambda q: q[:, :, None]), (lambda q: q[:, None, :])  # noqa: E731
        hit_ag = (obb_overlap(I(ag[..., 0]), I(ag[..., 1]), I(ag[..., 2]), I(al), I(aw),
                              J(ag[..., 0]), J(ag[..., 1]), J(ag[..., 2]), J(al), J(aw)) & J(av)).any(-1)
        hit_ego = obb_overlap(ag[..., 0], ag[..., 1], ag[..., 2], al, aw, self.x[:, None], self.y[:, None],
                              self.yaw[:, None], b.ego_size[sc, 0][:, None], b.ego_size[sc, 1][:, None])
        self.released |= new & ~hit_ag & ~hit_ego

    def _trigger_brakes(self):
        """A.1.2: every decision each candidate starts braking with probability 0.05 (once per episode)."""
        trig = self.brk_cand & (torch.rand(self.brk_cand.shape, generator=self.rng).to(self.device) < BRAKE_TRIG)
        ag, av = self.agent_state()
        trig &= av
        if not bool(trig.any()):
            return
        A = trig.shape[1]
        ar = torch.arange(A, device=self.device)[None]
        s_log = self.tab["S"][self.sc[:, None], ar, self.t.clamp(max=self.bank.T - 1)[:, None]]
        self.idm_s = torch.where(trig & ~self._live_mask(), s_log, self.idm_s)   # replay agents: from the log
        self.idm_v = torch.where(trig, torch.hypot(ag[..., 3], ag[..., 4]), self.idm_v)
        self.brk_on |= trig
        stay = trig & (torch.rand(trig.shape, generator=self.rng).to(self.device) < BRAKE_STAY)
        self.brk_stay |= stay
        self.brk_crawl |= stay & (torch.rand(trig.shape, generator=self.rng).to(self.device) < BRAKE_CRAWL)
        self.brk_cand &= ~trig

    def _idm_advance(self):
        """IDM / braking agents from step t to t + 1 (before VecEnv.step moves the ego and the clock)."""
        if self.tab is None or not bool(self._live_mask().any()):
            return
        b, sc, dev, P = self.bank, self.sc, self.device, IDM
        tab, A = self.tab, b.agents.shape[1]
        ag, av = self.agent_state()
        ar = torch.arange(A, device=dev)[None]
        t1 = (self.t + 1).clamp(max=b.T - 1)
        S1, V1 = tab["S"][sc[:, None], ar, t1[:, None]], tab["v"][sc[:, None], ar, t1[:, None]]
        # candidates ahead of each agent j: the ego (slot A) and every other valid agent
        cx = torch.cat([ag[..., 0], self.x[:, None]], 1)
        cy = torch.cat([ag[..., 1], self.y[:, None]], 1)
        cyaw = torch.cat([ag[..., 2], self.yaw[:, None]], 1)
        cv = torch.cat([torch.hypot(ag[..., 3], ag[..., 4]), self.v[:, None]], 1)
        cl = torch.cat([b.agents_size[sc, :, 0], b.ego_size[sc, 0][:, None]], 1)
        cw = torch.cat([b.agents_size[sc, :, 1], b.ego_size[sc, 1][:, None]], 1)
        cok = torch.cat([av, torch.ones_like(av[:, :1])], 1)
        c, si = torch.cos(ag[..., 2])[..., None], torch.sin(ag[..., 2])[..., None]
        dx, dy = cx[:, None] - ag[..., 0, None], cy[:, None] - ag[..., 1, None]          # (B, A, A+1)
        lx, ly = dx * c + dy * si, -dx * si + dy * c
        rel = wrap_angle(cyaw[:, None] - ag[..., 2, None]).abs()
        is_ego = torch.zeros_like(cok)
        is_ego[:, A] = True
        same_way = (rel < math.pi / 2) | (cv[:, None] < 1.0) | is_ego[:, None]   # oncoming traffic is not a leader
        not_self = ~torch.eye(A, A + 1, dtype=torch.bool, device=dev)[None]
        lead = cok[:, None] & not_self & same_way & (lx > 0) & (lx < P["look"]) & \
            (ly.abs() < (b.agents_size[sc, :, 1, None] + cw[:, None]) / 2 + 0.3)
        st = torch.cat([tab["static"][sc], torch.zeros_like(av[:, :1])], 1)[:, None]            # (B, 1, A+1)
        hit = torch.cat([tab["hits"][sc], torch.ones_like(av[:, :, None])], 2)                  # (B, A, A+1)
        lead &= ~st | hit                         # a static object counts only if the logged path runs into it
        gap = torch.where(lead, lx - (b.agents_size[sc, :, 0, None] + cl[:, None]) / 2, torch.full_like(lx, 1e3))
        g, k = gap.min(-1)
        vlead = (cv[:, None] * torch.cos(rel)).gather(-1, k[..., None])[..., 0]
        v = self.idm_v
        s_star = P["s_min"] + v * P["headway"] + v * (v - vlead) / (2 * math.sqrt(P["a_max"] * P["b"]))
        a_int = torch.where(g < 1e3, P["a_max"] * (1 - (s_star.clamp(min=0) / g.clamp(min=0.1)) ** 2),
                            torch.full_like(g, 1e3))
        a_trk = (P["kp"] * (S1 - self.idm_s) + P["kv"] * (V1 - v)).clamp(-6.0, P["a_max"])
        a = torch.minimum(a_trk, a_int).clamp(-8.0, 3.0)
        stay_a = torch.where(self.brk_crawl & (v <= CRAWL_V), torch.zeros_like(a), torch.full_like(a, -STAY_DECEL))
        a = torch.where(self.brk_on, torch.where(self.brk_stay, stay_a,
                                                 torch.full_like(a, -BRAKE_DECEL)), a)   # A.1.2: -10 m/s^2 until stopped
        v2 = (v + a * self.cfg.dt).clamp(0.0, 30.0)
        s2 = (self.idm_s + 0.5 * (v + v2) * self.cfg.dt).minimum(tab["S"][sc][..., -1])
        m = self._live_mask()
        spawn = av.logical_not() & b.agents_valid[sc[:, None], ar, t1[:, None]]   # (re)appears in the log
        self.idm_s = torch.where(m & ~spawn, s2, S1)
        self.idm_v = torch.where(m & ~spawn, v2, V1)
        self.brk_on &= ~spawn & ((v2 > 0) | self.brk_stay)    # stopped -> back to its provider (log or IDM), unless
        self.brk_stay &= self.brk_on                          # it stays (BRAKE_STAY)
        self.brk_crawl &= self.brk_on

    # --- PolicyFlow API
    def reset(self, ids=None):
        ids = self._sample(self.num_envs) if ids is None else torch.as_tensor(ids, device=self.device)
        super().reset(ids)
        z = torch.zeros(self.num_envs, device=self.device)
        return self._obs_dict(), {"time_outs": z}

    def _privileged(self):
        """(N, PRIV_DIM), see PRIV_DIM."""
        b, sc, t, dev = self.bank, self.sc, self.t, self.device
        T = b.T
        c, si = torch.cos(self.yaw)[:, None], torch.sin(self.yaw)[:, None]
        to_ego = lambda px, py: ((px - self.x[:, None]) * c + (py - self.y[:, None]) * si,  # noqa: E731
                                 -(px - self.x[:, None]) * si + (py - self.y[:, None]) * c)
        steps = [round(tau / self.cfg.dt) for tau in PRIV_T]
        base = [self.reactive.float(), (T - 1 - t).float() / (T - 1),
                (self.goal_s - self.s).clamp(0.0, 100.0) / 50.0, self.goal.float(),
                self.comf_bad.float(), self.ttc_bad.float(), (self.over_t / OVER_HOLD).clamp(max=2.0),
                self.a_real / self.cfg.action.accel_scale, self.launch_t]                  # chain state
        one = torch.ones_like(self.v)
        base += [self.last_q.get(k, one) for k in Q_KEYS]                          # this decision's reward terms
        ryaw, _ = route_frame(b, sc, self.s[:, None])
        base += [((self.s - b.ego_s[sc, t.clamp(max=T - 1)]) / 20.0).clamp(-3.0, 3.0),   # progress vs the expert
                 self.lat / 2.0, wrap_angle(ryaw[:, 0] - self.yaw) / math.pi,
                 ((self.v - b.speed_limit[sc]) / 5.0).clamp(-3.0, 3.0)]
        denom = b.expert_s_end[sc] - self.s0                                     # task success (see W_TASK)
        dc = denom.clamp(min=1e-3)
        base += [torch.where(denom < 2.0, one, (self.acc["progress"] / dc).clamp(0.0, 1.0)),
                 ((b.expert_s_end[sc] - b.ego_s[sc, t.clamp(max=T - 1)]) / dc).clamp(0.0, 1.0),
                 self.flag["collision"].float(), grade_sin(self) / 0.3]   # + road grade (12-06)
        raw = self.last_raw if hasattr(self, "last_raw") else torch.zeros(len(self.v), RAW_DIM, device=dev)
        if raw.shape[1] < RAW_DIM:
            raw = torch.zeros(len(self.v), RAW_DIM, device=dev)
        base += list(raw.unbind(1))
        gx, gy = to_ego(self.goal_xy[:, 0:1], self.goal_xy[:, 1:2])
        base += [(gx[:, 0] / 50.0).clamp(-3.0, 3.0), (gy[:, 0] / 50.0).clamp(-3.0, 3.0), self.phi]
        solid = solid_rays(b, sc, self.x, self.y, self.yaw) / RAY_SAMPLES[-1]
        base += list(solid.unbind(1))
        offs = torch.tensor(PRIV_ROUTE, device=dev)[None]
        rx, ry = route_points(b, sc, self.s[:, None] + offs)
        _, rk = route_frame(b, sc, self.s[:, None] + offs)
        route_ahead = [to_ego(rx, ry)[1] / 20.0, (rk / self.cfg.obs.curv_scale).clamp(-4.0, 4.0)]
        ef = []
        for k in steps:
            L = b.ego_log[sc, (t + k).clamp(max=T - 1)]
            ex, ey = to_ego(L[:, 0:1], L[:, 1:2])
            ef += [ex[:, 0] / 20.0, ey[:, 0] / 20.0]
        ag, av = self.agent_state()
        d2 = torch.where(av, (ag[..., 0] - self.x[:, None]) ** 2 + (ag[..., 1] - self.y[:, None]) ** 2,
                         torch.full_like(ag[..., 0], float("inf")))
        k_ = min(PRIV_AG, d2.shape[1])
        idx = d2.topk(k_, largest=False).indices                                  # (N, k)
        g = lambda z: torch.gather(z, 1, idx)  # noqa: E731
        sel = g(av.float()) * torch.isfinite(g(d2)).float()
        live = self._live_mask() if self.tab is not None else torch.zeros_like(av)
        fut = []
        for k in steps:
            lg, lv = logged_agents(b, sc, (t + k).clamp(max=T - 1))
            fx, fy, fv = lg[..., 0], lg[..., 1], (lv & self.released).float()
            if self.tab is not None and bool(live.any()):
                p, _ = _path_lookup(self.tab, sc, self.idm_s + self.idm_v * k * self.cfg.dt)
                fx, fy = torch.where(live, p[..., 0], fx), torch.where(live, p[..., 1], fy)
                fv = torch.where(live, av.float(), fv)
            lx, ly = to_ego(g(fx), g(fy))
            v_ = g(fv) * sel
            fut += [lx / 50.0 * v_, ly / 50.0 * v_, v_]
        brk = g((self.brk_cand | self.brk_on).float()) * sel
        avx, avy = g(ag[..., 3]), g(ag[..., 4])
        cur = [(avx * c + avy * si) / 10.0 * sel, (-avx * si + avy * c) / 10.0 * sel,
               g(b.agents_size[sc][..., 0]) / 10.0 * sel, g(b.agents_size[sc][..., 1]) / 5.0 * sel]
        agf = torch.stack(fut + [brk, g(live.float()) * sel] + cur, -1)          # (N, k, 3 len(PRIV_T) + 6)
        if k_ < PRIV_AG:
            agf = torch.cat([agf, torch.zeros(agf.shape[0], PRIV_AG - k_, agf.shape[2], device=dev)], 1)
        timers = torch.stack([(self.slow_t / SLOW_HOLD).clamp(max=2.0), (self.block_t / BLOCK_WAIT).clamp(max=2.0),
                              self.pass_t / PASS_T, (self.restart_t / RESTART_HOLD).clamp(max=2.0)], 1)
        return torch.cat([torch.stack(base + ef, 1), torch.cat(route_ahead, 1), agf.flatten(1), timers], 1)

    def _obs_dict(self):
        hist = self.hist if hasattr(self, "hist") else hist_from_log(self.bank, self.sc, self.t, self.cfg)  # VecEnv init
        o = plant_obs(self.bank, self.sc, self.x, self.y, self.yaw, self.v, self.s, self.t, hist,
                      agents=self.agent_state())
        if not hasattr(self, "over_t"):                      # VecEnv init: our buffers do not exist yet
            return {"actor_observations": o, "critic_observations": None}
        return {"actor_observations": o, "critic_observations": torch.cat([o, self._privileged()], 1)}

    def _chain(self, u):
        """One sim step of the deploy control chain (CHAIN): the command -> what the zoox realizes."""
        dt, acs = self.cfg.dt, self.cfg.action.accel_scale
        a = (u[:, 0] * acs).clamp(max=CHAIN["a_max"])
        a = torch.where(a <= CHAIN["hard_brake"], torch.full_like(a, CHAIN["a_min"]), a)   # stop_request: full brake
        rest = self.v < CHAIN["hold_v"]
        # fresh: the fit holds for a >= 0.2 (measured 0.2 .. 2.2); below it the delay is capped at a = 0.2's 4.2 s
        # (12-05: uncapped, a 0.01-0.1 command meant 8-80 s at rest and RL learned to sit at the start)
        k_launch = torch.where(self.fresh, CHAIN["fresh_k"], CHAIN["hold_v"])
        a_l = torch.where(self.fresh, a.clamp(min=0.2), a.clamp(min=1e-3))
        wait = rest & (a > 0) & ((self.launch_t < CHAIN["launch_dead"] + k_launch / a_l) | (a < CHAIN["a_launch_min"]))
        self.launch_t = torch.where(rest & (a > 0), self.launch_t + dt, torch.zeros_like(a))
        tau = torch.where(a <= CHAIN["hard_brake"], CHAIN["tau_hard"], CHAIN["tau"])         # full brake builds slower
        # grade: the actuation's feed-forward rides on the command, the pedal limits clip the sum (see GRADE)
        gs = grade_sin(self) * G_ACC
        ff = CHAIN["grade_gain"] * gs * (self.v / CHAIN["ff_fade_v"]).clamp(0.0, 1.0)
        a = torch.where(a <= CHAIN["hard_brake"], a, (a + ff).clamp(CHAIN["a_min"], CHAIN["a_max"]))
        lag = self.a_real + (torch.where(wait, torch.zeros_like(a), a) - self.a_real) * (dt / (tau + dt))
        self.a_real = torch.where(rest & (a > 0) & ~wait, a, lag)          # launch: no lag after the dead time
        self.grade_g = gs
        gain = torch.where(self.v < CHAIN["k_slow_v"], CHAIN["k_gain_slow"], 1.0)
        self.k_real = self.k_real + (u[:, 1] * gain - self.k_real) * (dt / (CHAIN["tau_k"] + dt))   # steering lag
        self.fresh = self.fresh & rest                                       # gone once the car has moved
        a_out = self.a_real - gs                                             # gravity on what the pedals give
        # at rest the stop-hold brake (0.18, ~2 m/s^2, holds 20 %) keeps the car until it launches: no rolling off a
        # slope while waiting or braking, and an uphill launch that gravity outweighs stays put
        held = rest & (wait | (a <= 0) | (a_out < 0))
        a_out = torch.where(held, torch.zeros_like(a_out), a_out)
        return torch.stack([a_out / acs, self.k_real], 1)

    def step(self, u):
        dev = self.device
        u = torch.as_tensor(u, dtype=torch.float32, device=dev).clamp(-1.0, 1.0)
        u = go_rule(u, self.v, self.cfg.action.accel_scale)   # (accel, curv, go) -> (accel, curv); the rest is 2-dim
        w_g = getattr(self, "w_guide", 0.0)                   # expert guide reward for this decision's action, asked
        every = getattr(self, "guide_every", 2)               # every `every` decisions (x every: same expected sum;
        self.n_dec = getattr(self, "n_dec", 0) + 1            # the planner calls are the cost: 512 envs ~1.8 s)
        guide_on = getattr(self, "guide", None) is not None and w_g > 0 and self.n_dec % every == 0
        if guide_on:                                          # the planners work on this state while the GPU steps
            self.guide.send(self)
        u_exec = project_action(self, u) if self.project else u          # safety layer: not in the reward
        self.interv += ((u_exec - u).abs().sum(1) > 1e-3).float()
        # deploy actuation (snu_taxi_actuation): no positive accel at or above v_top (SPEED_CAP / limit x V_MAX_FACTOR)
        top = self.v >= v_top(self.bank, self.sc)
        u_exec = torch.stack([torch.where(top, u_exec[:, 0].clamp(max=0.0), u_exec[:, 0]), u_exec[:, 1]], 1)
        if self.front_brake:
            self._trigger_brakes()

        f0 = {k: v.clone() for k, v in self.flag.items()}
        v0, yaw0 = self.v.clone(), self.yaw.clone()
        done = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
        coll = torch.zeros_like(done)
        reach = torch.zeros_like(done)
        for _ in range(DECISION):
            c0 = self.flag["collision"].clone()
            self._idm_advance()
            _, _, d, _ = VecEnv.step(self, self._chain(u_exec) if self.chain else u_exec)
            done |= d
            coll |= self.flag["collision"] & ~c0          # any new contact, also when stopped / not our fault (user)
            self._release()
            reach |= torch.hypot(self.x - self.goal_xy[:, 0], self.y - self.goal_xy[:, 1]) < GOAL_RADIUS
        fault = self.flag["at_fault"] & ~f0["at_fault"]
        coll |= fault                                         # an at-fault contact is a collision (v >= stop speed)
        off = self.flag["offroad"] & ~f0["offroad"]
        terminated = coll | off
        slow_pen = self._pass_state()
        h = collision_penalty(v0.maximum(self.v)) * coll.float() + offroad_penalty(self.v) * off.float()
        soft = self._quality(u_exec, v0, yaw0, fault)
        pay = reach & ~self.goal
        self.goal |= pay
        # goal-distance shaping (ours, user): potential = -(route distance left to the goal) / (distance at start);
        # the increments sum to W_GOALDIST at arrival, nothing after it
        phi = torch.where(self.goal, torch.zeros_like(self.phi),
                          -((self.goal_s - self.s).clamp(min=0.0) / self.goal_d0))
        shaping = W_GOALDIST * (phi - self.phi)
        self.phi = phi
        # history: the decision just executed (start speed, measured accel, commanded curvature while moving)
        self.hist = hist_update(self.hist, v0, self.v, u_exec[:, 1], DECISION * self.cfg.dt, self.cfg.action.accel_scale)
        # sustained overspeed (ours)
        over = self.v - self.bank.speed_limit[self.sc] - OVER_MARGIN
        self.over_t = torch.where(over > 0, self.over_t + DECISION * self.cfg.dt, torch.zeros_like(over))
        pen = W_OVER * (over / OVERSPEED_TOL).clamp(0.0, 1.0) * (self.over_t >= OVER_HOLD).float()
        lat_a = self.v ** 2 * (u_exec[:, 1] * self.cfg.action.curv_scale).abs()
        pen = pen + W_LAT * ((lat_a - LAT_A) / 2.0).clamp(0.0, 1.0)
        r = torch.where(terminated, h, W_GOAL * pay.float() + soft + shaping - pen - slow_pen)   # hard step: h only
        if guide_on:
            lab, ok = self.guide.recv(self)
            r = r + self.guide.score(lab, ok, u, w_g * every) * (~terminated).float()
        done |= terminated
        timeout = done & ~terminated
        if bool(timeout.any()):                                  # task success at the window end (see W_TASK)
            denom = self.bank.expert_s_end[self.sc] - self.s0
            pr = (self.acc["progress"] / denom.clamp(min=1e-3)).clamp(0.0, 1.0)
            pr = torch.where(denom < 2.0, torch.ones_like(pr), pr)   # the expert itself stood: waiting cleanly is success
            ok = timeout & ~self.flag["collision"] & ~self.flag["offroad"]
            bonus = W_TASK * ((pr - TASK_PR[0]) / (TASK_PR[1] - TASK_PR[0])).clamp(0.0, 1.0) \
                + W_TASK_TOP * ((pr - TASK_PR[1]) / (1.0 - TASK_PR[1])).clamp(0.0, 1.0)
            r = r + bonus * ok.float()
        self.ret += r

        info = {"time_outs": timeout.float()}
        if bool(done.any()):
            idx = done.nonzero(as_tuple=True)[0]
            ep = self._episode(idx)
            ep["interventions"] = self.interv[idx] / self.H
            ep["goal"] = self.goal[idx].float()
            ep["return"] = self.ret[idx].clone()
            ep["reactive"] = self.reactive[idx].float()
            info["episodes"] = ep
            if getattr(self, "keep_final", False):         # render_plant: the state the episode ended in
                ag, av = self.agent_state()
                ep["final_ego"] = torch.stack([self.x, self.y, self.yaw, self.v], 1)[idx]
                ep["final_ag"], ep["final_av"] = ag[idx], av[idx]
            self._place(idx, self._sample(int(idx.numel())))
        return self._obs_dict(), r, terminated, info

    def _pass_state(self):
        """Update the slow / blocked / pass timers after a decision; returns the slow penalty (see SLOW_FRAC)."""
        (gap, _), _, (k, vlead), (ja, side, ok) = corridor(self, full=True)
        (gcore, _), _, _ = corridor(self, core=True)
        self.avoid = (gap < AVOID_DIST) & (gcore > gap + 0.5)          # nearest object clips only our side
        aw_k = self.bank.agents_size[self.sc].gather(1, k[:, None, None].expand(-1, 1, 2))[:, 0, 1]
        side_k = side.gather(1, k[:, None])[:, 0]
        need = (side_k.abs() - (aw_k + self.bank.ego_size[self.sc, 1]) / 2 - AVOID_CLEAR).abs()   # |lat| just clear of it
        # kept while passing (the object leaves the ego's corridor once it is alongside), reset on a clear lane
        self.allow_lat = torch.where(self.avoid, torch.maximum(self.allow_lat, need),
                                     torch.where(self.pass_t > 0, self.allow_lat, torch.zeros_like(self.allow_lat)))
        near = gap < BLOCK_DIST
        typ = self.bank.agents_type[self.sc].gather(1, k[:, None])[:, 0]
        follow = near & (typ == 0) & (vlead > BLOCK_V)                     # a moving vehicle ahead: a queue
        # a queue (user 12-02): the stopped car sits in the lane centre and another car stands in the lane centre
        # within QUEUE_GAP m ahead of it -> traffic, not an obstacle: no pass window. A bus / parked cars sit toward
        # the curb (centre >= 1 m off the route), a lone broken-down car has nobody ahead: both still open it.
        veh = ok & (self.bank.agents_type[self.sc] == 0)
        centred = veh & (side.abs() < QUEUE_LAT)
        jk = ja.gather(1, k[:, None])
        ahead_of = (ja > jk) & (ja <= jk + QUEUE_GAP) & (torch.arange(ja.shape[1], device=ja.device)[None] != k[:, None])
        queue = centred.gather(1, k[:, None])[:, 0] & (centred & ahead_of).any(1)
        blocked = near & ((vlead.abs() <= BLOCK_V) | (typ == 1)) & ~queue  # stopped object, or a walker in our path
        dt = DECISION * self.cfg.dt
        self.block_t = torch.where(blocked, self.block_t + dt, torch.zeros_like(self.block_t))
        self.pass_t = torch.where(self.block_t >= BLOCK_WAIT, torch.full_like(self.pass_t, PASS_T),
                                  (self.pass_t - dt).clamp(min=0.0))
        v_ref = SLOW_FRAC * target_speed(self.bank, self.sc)
        slow = (self.v < v_ref) & ~follow & ~self.goal
        self.slow_t = torch.where(slow, self.slow_t + dt, torch.zeros_like(self.slow_t))
        idle = (self.v < 0.3) & ~near & ~self.goal
        self.idle_t = torch.where(idle, self.idle_t + dt, torch.zeros_like(self.idle_t))
        stuck = (self.v < 0.3) & near & (typ == 0) & ((vlead > RESTART_V) | (gap > RESTART_GAP)) & ~self.goal
        self.restart_t = torch.where(stuck, self.restart_t + dt, torch.zeros_like(self.restart_t))
        return W_SLOW * ((v_ref - self.v) / v_ref).clamp(0.0, 1.0) * (self.slow_t >= SLOW_HOLD).float() \
            + W_RESTART * (self.restart_t >= RESTART_HOLD).float() + W_IDLE * (self.idle_t >= IDLE_HOLD).float()

    def _quality(self, u, v0, yaw0, fault):
        """(1/H) prod_k q_k over the decision just executed; per-term scores kept in self.last_q."""
        b, sc, v = self.bank, self.sc, self.v
        el, ew = b.ego_size[sc, 0], b.ego_size[sc, 1]
        q = {"overspeed": (1.0 - (v - b.speed_limit[sc]) / OVERSPEED_TOL).clamp(0.0, 1.0)}   # center_line.py:605
        # cross-lane (off_road.py:218): the ego box touches a solid lane marking (raster bit 2), 0.35 m grid
        bx, by = box_points(self.x, self.y, self.yaw, el - 2 * CROSS_SHRINK, ew - 2 * CROSS_SHRINK, 15, 7, edge_only=False)
        cross = drivable_at(b, sc, bx, by, bit=2).any(-1)
        q_cross = torch.where(self.pass_t > 0, torch.full_like(v, Q_CROSS_PASS), torch.full_like(v, Q_CROSS))  # ours: pass
        q["cross_lane"] = torch.where(cross, q_cross, torch.ones_like(v))
        d = self.lat.abs()                                    # centre_line.py:290-308, 1 while crossing a lane
        q_c = 1.0 - (1.0 - CENTER_MIN) * (d / (d + D_LANE - ew / 2).clamp(min=1e-3)).clamp(0.0, 1.0)
        d_o = (d - self.allow_lat).clamp(min=0.0)            # beyond what clearing the object needs (AVOID_CLEAR)
        q_o = 1.0 - (1.0 - CENTER_MIN) * (d_o / (d_o + D_LANE - ew / 2).clamp(min=1e-3)).clamp(0.0, 1.0)
        free = cross | self.avoid
        q["centerline"] = torch.where(free & (self.allow_lat > 0), q_o, torch.where(free, torch.ones_like(v), q_c))
        # curb (center_line.py:269-287): the box grown by 0.7 m has a perimeter point off the drivable area
        bx, by = box_points(self.x, self.y, self.yaw, el + 2 * CURB_MARGIN, ew + 2 * CURB_MARGIN, 9, 5, edge_only=True)
        near_curb = ~drivable_at(b, sc, bx, by).all(-1)
        q["curb"] = torch.where(near_curb, 0.5 * (1.0 - 0.7 * (v / 11.11).sqrt()).clamp(0.3, 1.0), torch.ones_like(v))
        # comfort (comfort.py:224-265, 172-186) on the executed motion, finite differences over the 0.2 s decision
        # (the reference smooths with a Savitzky-Golay filter over the history first; skipped here)
        dtd = DECISION * self.cfg.dt
        acc = (v - v0) / dtd
        yaw_rate = wrap_angle(self.yaw - yaw0) / dtd
        lat = 0.5 * (v + v0) * yaw_rate                       # v^2 kappa
        p = self.prev
        ok = comfort_ok(acc, lat, (acc - p["a"]) / dtd, (lat - p["lat"]) / dtd, yaw_rate,
                        (yaw_rate - p["yaw_rate"]) / dtd)
        self.prev = {"a": acc, "lat": lat, "yaw_rate": yaw_rate}
        q["comfort"], self.comf_bad = sticky(torch.where(ok, torch.ones_like(v), torch.full_like(v, Q_COMFORT)),
                                             self.comf_bad, ~ok, STICKY_COMFORT)
        ag, av = self.agent_state()                           # ttc (nuplan_ttc.py)
        ttc = time_to_collision(self, ag, av, fault)
        q["ttc"], self.ttc_bad = sticky(((ttc - TTC_MIN) / (TTC_HORIZON - TTC_MIN)).clamp(0.0, 1.0),
                                        self.ttc_bad, ttc <= TTC_MIN, STICKY_TTC)
        self.last_q = q
        f = lambda z, sc_: torch.nan_to_num(z / sc_, nan=0.0).clamp(-3.0, 3.0)  # noqa: E731
        self.last_raw = torch.stack([f(acc, 4.0), f(lat, 5.0), f((acc - p["a"]) / dtd, 4.0),
                                     f((lat - p["lat"]) / dtd, 4.0), f(yaw_rate, 1.0), f((yaw_rate - p["yaw_rate"]) / dtd, 2.0),
                                     ttc.clamp(0.0, TTC_HORIZON) / TTC_HORIZON, cross.float(), near_curb.float()], 1)
        return torch.stack(list(q.values())).prod(0) / self.H


def corridor(env, ahead=60, core=False, full=False):
    """Nearest object in the ego's corridor ALONG THE ROUTE (a straight corridor caught oncoming traffic in
    curves and braked for it): (gap [m], closing speed [m/s]), and the nearest pedestrian's surface distance [m]."""
    b, sc = env.bank, env.sc
    ag, ok = env.agent_state()
    ss = env.s[:, None] + torch.arange(ahead + 2, device=env.device, dtype=torch.float32)[None]   # 1 m apart
    px, py = route_points(b, sc, ss)                                                          # (B, K)
    d2 = (ag[..., 0, None] - px[:, None]) ** 2 + (ag[..., 1, None] - py[:, None]) ** 2         # (B, A, K)
    dmin, j = d2[..., :-1].min(-1)
    tx = (px[:, 1:] - px[:, :-1]).gather(1, j)                                                # route tangent there
    ty = (py[:, 1:] - py[:, :-1]).gather(1, j)
    vlong = (ag[..., 3] * tx + ag[..., 4] * ty) / torch.hypot(tx, ty).clamp(min=1e-6)
    el, ew = b.ego_size[sc, 0][:, None], b.ego_size[sc, 1][:, None]
    al, aw = b.agents_size[sc, :, 0], b.agents_size[sc, :, 1]
    ped = b.agents_type[sc] == 1
    gap = j.float() - (el + al) / 2
    # oncoming traffic (moving against the route) is not something to stop for: the corridor clips it in curves
    # lateral test relative to the EGO's lateral offset, not the route centre: while overtaking (ego in the next lane)
    # a car parked on the route must not count as "ahead", or the projection brakes the pass
    px0, py0 = px.gather(1, j), py.gather(1, j)
    side = (tx * (ag[..., 1] - py0) - ty * (ag[..., 0] - px0)) / torch.hypot(tx, ty).clamp(min=1e-6)   # + = left
    # walkers: only on the drivable area or heading for the route (> 0.3 m/s) (ours: the corridor, 1 m wider for every
    # walker, held the ego at walking pace behind walkers going its way at the road edge, 2.1 m off its centre)
    vlat = (-ty * ag[..., 3] + tx * ag[..., 4]) / torch.hypot(tx, ty).clamp(min=1e-6)        # + = to the left
    toward = ped & (side * vlat < 0) & (vlat.abs() > 0.3)
    ped_in = drivable_at(b, sc, ag[..., 0], ag[..., 1]) | toward
    # a walker walking along the road edge (SNU walkers use the edge line) only counts when it overlaps the ego's path
    half = (ew + aw) / 2 + torch.where(ped, CORR_MARGIN_PED, CORR_MARGIN_VEH)   # walkers: no extra 1 m (user 11-27)
    if core:                                    # vehicles: must reach the ego's central band (walkers unchanged)
        half = torch.where(ped, half, aw / 2 + CORE_HALF)
    inside = ok & ((side - env.lat[:, None]).abs() < half) & (dmin.sqrt() < half + 6.0) & (j > 0) & (j < ahead) \
        & (vlong > -1.0) & (~ped | ped_in)
    gap = torch.where(inside, gap, torch.full_like(gap, 1e3))
    k = gap.argmin(1, keepdim=True)
    g = gap.gather(1, k)[:, 0]
    vlead = vlong.gather(1, k)[:, 0]
    closing = (env.v - vlead) * (g < 1e3).float()
    wd = torch.where(ok & ped, torch.hypot(ag[..., 0] - env.x[:, None], ag[..., 1] - env.y[:, None]) - (el + al) / 2,
                     torch.full_like(gap, 1e3)).min(1).values
    if full:                                    # + per agent: (route index ahead, lateral from the route, valid)
        return (g, closing), wd, (k[:, 0], vlead), (j, side, ok)
    return (g, closing), wd, (k[:, 0], vlead)


def project_action(env, u, ttc_max=2.0, margin=1.0):   # binds on 0.3 % of logged expert decisions
    """Rule-based safety projection of the normalised action: the acceleration is capped by the stopping distance
    to the nearest object in the route corridor when time to collision < ttc_max. Curvature is left alone
    (a drivable-arc check swerved into other cars; off-road is penalised and ends the episode instead)."""
    acfg = env.cfg.action
    a = u[:, 0] * acfg.accel_scale
    (gap, closing), _, _ = corridor(env, core=True)
    need = (closing > 0.1) & (gap / closing.clamp(min=0.1) < ttc_max)
    a_cap = -closing ** 2 / (2 * (gap - margin).clamp(min=0.3))
    a = torch.where(need, a.minimum(a_cap.clamp(min=-acfg.accel_scale)), a)
    if REAR_GUARD:
        stop = torch.where(env.v < CHAIN["hold_v"], torch.zeros_like(a), torch.full_like(a, -RG_BRAKE))   # at rest: stay
        a = torch.where(rear_merge_block(env, a), a.minimum(stop), a)
    return torch.stack([a / acfg.accel_scale, u[:, 1]], 1).clamp(-1.0, 1.0)


# Rear-merge guard (12-07, eval bay departures Bmatd/Bpowerd: the policy launched into a non-reactive bus flow from
# behind; corridor() only looks ahead). Off by default (the report's numbers are without it); PLANTSIM_REAR_GUARD=1.
# ponytail: hand-tuned rule, not trained with; a learned yield (reward / DAgger on such scenes) is the real fix.
REAR_GUARD = os.environ.get("PLANTSIM_REAR_GUARD", "0") == "1"
RG_BRAKE = 2.5              # m/s^2 when blocked while rolling (a = 0 kept creeping into the lane at 0.6 m/s)
RG_V, RG_H, RG_DT, RG_TTC, RG_LAT0 = 4.0, 4.0, 0.2, 3.0, 1.0


def rear_merge_block(env, a=None):
    """(B,) bool: TTC guard for agents behind / alongside (corridor() only sees ahead). The ego is predicted along its
    route with accel max(a, A_LAUNCH) (its lateral offset fading out over the horizon), every vehicle that is not in
    front of it (ego-frame x < half its length) and not straight behind in its own lane (|y| > RG_LAT0) at constant
    velocity; a box overlap within RG_TTC s blocks positive accel while the ego is slow (< RG_V). A bus standing behind
    gives no TTC until it moves; then the ego, still in its launch delay, is held."""
    b, sc = env.bank, env.sc
    ag, ok = env.agent_state()
    c, s = torch.cos(env.yaw)[:, None], torch.sin(env.yaw)[:, None]
    dx, dy = ag[..., 0] - env.x[:, None], ag[..., 1] - env.y[:, None]
    lx, ly = dx * c + dy * s, -dx * s + dy * c
    el, ew = b.ego_size[sc, 0], b.ego_size[sc, 1]
    al, aw = b.agents_size[sc, :, 0], b.agents_size[sc, :, 1]
    cand = ok & (b.agents_type[sc] != 1) & (lx < el[:, None] / 2) & (lx > -60.0) & (ly.abs() > RG_LAT0)
    acc = torch.full_like(env.v, A_LAUNCH) if a is None else a.clamp(min=A_LAUNCH)
    ts = torch.arange(1, round(RG_H / RG_DT) + 1, device=env.device, dtype=torch.float32) * RG_DT   # (K,)
    # ponytail: 3 s at full accel. CARLA Bmatd/Bpowerd gap5 still fail: the ego merges ahead of a faster non-reactive
    # bus pair 60+ m back that rear-ends it ~15 s later; an 8 s horizon with a cruise cap did not fix that and stopped
    # the ego half out of the bay (Biceed). Needs a "never merge ahead of a faster vehicle" rule, not a longer TTC.
    ds = env.v[:, None] * ts + 0.5 * acc[:, None] * ts ** 2                                      # (B, K)
    rx, ry = route_points(b, sc, env.s[:, None] + ds)
    qx, qy = route_points(b, sc, env.s[:, None] + ds + 0.5)       # heading by difference: the deploy node's bank has
    ryaw = torch.atan2(qy - ry, qx - rx)                           # no route_yaw table
    off = env.lat[:, None] * (1.0 - ts / RG_H)                                                    # + = left
    ex, ey = rx - off * torch.sin(ryaw), ry + off * torch.cos(ryaw)
    hit = torch.zeros_like(cand)
    for k in range(len(ts)):
        px, py = ag[..., 0] + ag[..., 3] * ts[k], ag[..., 1] + ag[..., 4] * ts[k]
        hit |= obb_overlap(ex[:, k, None], ey[:, k, None], ryaw[:, k, None], el[:, None], ew[:, None],
                           px, py, ag[..., 2], al, aw) & ts[k].le(RG_TTC)
    return (env.v < RG_V) & (hit & cand).any(1)


def go_rule(u, v, accel_scale=8.0):
    """(N, 3) policy action (accel, curvature, go) + speed (N,) -> (N, 2) command (see ACT_DIM). 2-dim u passes."""
    if u.shape[1] == 2:
        return u
    rest, go = v < CHAIN["hold_v"], u[:, 2] > 0
    a = torch.where(rest & go, u[:, 0].clamp(min=A_LAUNCH / accel_scale), torch.where(rest, u[:, 0].clamp(max=0.0), u[:, 0]))
    return torch.stack([a, u[:, 1]], 1)


def act_dim(actor):
    return actor.model["variance"]._log_std.shape[0]


def expert_u(bank, sc, t, cfg, dim=2):
    """The expert's normalised action over the decision starting at step t (mean of its DECISION steps); dim 3 adds
    the go label (+1: the logged expert moves within GO_AHEAD s, -1: it stays)."""
    scale = torch.tensor([cfg.action.accel_scale, cfg.action.curv_scale], device=sc.device)
    acts = torch.stack([bank.expert_act[sc, (t + i).clamp(max=bank.T - 1)] for i in range(DECISION)]).mean(0)
    u = (acts / scale).clamp(-1.0, 1.0)
    if dim == 2:
        return u
    k = int(round(GO_AHEAD / cfg.dt))
    vs = torch.stack([bank.ego_log[sc, (t + i).clamp(max=bank.T - 1), 3] for i in range(k + 1)], 1)
    return torch.cat([u, ((vs > STOP_V).any(1).float() * 2 - 1)[:, None]], 1)


def logged_obs(bank, sc, t):
    """Observation at the logged ego state (BC inputs)."""
    L = bank.ego_log[sc, t]
    return plant_obs(bank, sc, L[:, 0], L[:, 1], L[:, 2], L[:, 3], bank.ego_s[sc, t], t,
                     hist_from_log(bank, sc, t, bank.cfg))


def unexplained_stop(obs, u, a_go=0.3, ahead=20.0, half=3.0, accel_scale=8.0):
    """BC samples where the expert stands still and stays (a < a_go m/s^2) with nothing in front within ``ahead`` m
    and +-``half`` m: red lights / stop signs, which the policy cannot see. Learnt as they are, they teach "stopped
    with a clear road -> stay" (the CARLA bus-stop timeouts)."""
    ego, _, _, objs, _, _ = split_obs(obs)
    ox, oy = objs[..., 1], objs[..., 2]
    ped = objs[..., 0] == PLANT_CLASS[1]                   # a walker blocks only inside the lane (ours: one on the
    half_ = torch.where(ped, torch.full_like(oy, D_LANE), torch.full_like(oy, half))   # sidewalk at 2 m is no reason)
    blocked = ((objs[..., 0] > 0) & (ox > 0) & (ox < ahead) & (oy.abs() < half_)).any(1)
    return (ego[:, 0] < STOP_V) & (u[:, 0] * accel_scale < a_go) & ~blocked


# ----------------------------------------------------------------------------- closed-loop evaluation
@torch.no_grad()
def evaluate(actor, bank, cfg, ids, project=True, batch=256, reactive=False, chain=False):
    """Deterministic closed loop (flow x0 = 0) from the logged start; mean episode metrics. ``reactive``: every
    moving vehicle is an IDM agent (else log replay)."""
    actor.eval()
    out = {}
    ids = torch.as_tensor(ids, device=bank.route.device)
    for a in range(0, len(ids), batch):
        sub = ids[a:a + batch]
        env = PlantEnv(bank, cfg, num_envs=len(sub), project=project, reactive_frac=1.0 if reactive else 0.0, chain=chain)
        obs, _ = env.reset(sub)
        alive = torch.ones(len(sub), dtype=torch.bool, device=env.device)
        while bool(alive.any()):
            x0 = torch.zeros(len(sub), act_dim(actor), device=env.device)
            u, _ = actor.sample(x0, obs["actor_observations"], n_samples=len(sub))
            obs, _, _, info = env.step(u)
            if "episodes" in info:
                ep = info["episodes"]
                first = alive[ep["env_index"]]
                for k in ("score", "at_fault", "offroad", "collision", "progress_ratio", "interventions", "goal"):
                    out.setdefault(k, []).append(ep[k][first].cpu())
                # strict success (the design doc's / CARLA eval's unit, 12-04): goal reached in the window, no
                # collision of any kind, no off-road (the off-road judge is the eval's lane test on SNU windows)
                st = ep["goal"].bool() & ~ep["collision"].bool() & ~ep["offroad"].bool()
                out.setdefault("strict", []).append(st[first].float().cpu())
                alive[ep["env_index"][first]] = False
    actor.train()
    return {k: float(torch.cat(v).mean()) for k, v in out.items()}


def overtake_windows(bank, ids, ego_w=EGO_SIZE[1]):
    """Windows in ids where the expert drives past a standing vehicle (median speed < 0.5 m/s) that blocked its lane
    ahead (same direction, 3-30 m ahead, bodies overlapping laterally by > 0.2 m): the overtaking examples BC
    up-weights (train_bc --pass-weight)."""
    import numpy as np
    E, A = bank.ego_log.cpu().numpy(), bank.agents.cpu().numpy()
    V, S, Ty = bank.agents_valid.cpu().numpy(), bank.agents_size.cpu().numpy(), bank.agents_type.cpu().numpy()
    out = []
    for i in ids:
        for j in np.nonzero((Ty[i] == 0) & (V[i].sum(1) >= 20))[0]:
            ts = np.nonzero(V[i, j])[0]
            if np.median(np.hypot(A[i, j, ts, 3], A[i, j, ts, 4])) > 0.5:
                continue
            for t in ts[::5]:
                c, s_ = np.cos(E[i, t, 2]), np.sin(E[i, t, 2])
                rel = A[i, j, t, :2] - E[i, t, :2]
                lon, lat = rel @ (c, s_), rel @ (-s_, c)
                if 3 < lon < 30 and abs(lat) < (S[i, j, 1] + ego_w) / 2 - 0.2 and np.cos(A[i, j, t, 2] - E[i, t, 2]) > 0.7:
                    if ((E[i, t:, :2] - A[i, j, t, :2]) @ (c, s_) > S[i, j, 0] / 2 + 1.0).any():
                        out.append(int(i))
                    break
            if out and out[-1] == i:
                break
    return out


def route_split(tokens, val_frac=0.05):
    """Train / val scenario indices, split by CARLA route (windows of one route overlap by 5 s)."""
    import zlib
    val = [i for i, t in enumerate(tokens) if zlib.crc32(t.rsplit("__", 1)[0].encode()) % 1000 < val_frac * 1000]
    vs = set(val)
    return [i for i in range(len(tokens)) if i not in vs], val


def moving_ids(bank, ids, min_travel=5.0, keep_still=0.0, seed=0):
    """``ids`` restricted to windows where the expert drives >= min_travel m (28 % of the CARLA windows are
    queues / stuck routes where it moves < 1 m: they make progress ratios noise), plus a ``keep_still``
    fraction of the others (waiting is a behaviour too)."""
    ids = torch.as_tensor(ids)
    travel = (bank.expert_s_end - bank.ego_s[:, 0]).cpu()[ids]
    g = torch.Generator().manual_seed(seed)
    keep = (travel >= min_travel) | (torch.rand(len(ids), generator=g) < keep_still)
    return ids[keep].tolist()


def no_dropout(module):
    """RL: PolicyFlow's ratio compares the training model with its frozen eval copy (model_last). PlanT's dropout
    (embedding 0.1, BERT hidden / attention 0.1) made the two differ with identical weights: KL 1.5-4 per update
    at lr ~0. -> every dropout off."""
    for m in module.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
        if hasattr(m, "dropout_prob"):          # BERT SDPA attention keeps its rate as a float
            m.dropout_prob = 0.0
    return module


def within_eval(token):
    """False for a hard scene beyond the team's eval set v2 (user 12-06): oncoming car over the centre line by >= 1 m
    (eval: invade_m 0.3 / 0.5) or a bus at the stop sticking >= 1.5 m into the lane (eval: p 0 / 1)."""
    import re
    m = re.search(r"\+(onc|bus|busgo)(-?[0-9.]+)", token)
    if not m:
        return True
    p = float(m.group(2))
    return p < 1.0 if m.group(1) == "onc" else p < 1.5


def is_snu(token):
    """Window from our SNU campus map collection (route folder "_Rep0_snu_eng_upper_drive_...")."""
    return "snu_eng_upper" in token.split("__")[1]


def attach_grade(bank):
    """bank.grade: (z map tensor, ox, oy, ppm, scenario origins (S, 2), has-z mask (S,)) for the chain's grade term,
    cached on the bank; None when no window's town has a <town>_z.npy."""
    if hasattr(bank, "grade"):
        return bank.grade
    from minisim.scenario import H5_DIR
    import h5py
    town = "snu_eng_upper"
    path = os.path.join(H5_DIR, f"{town}_z.npy")
    dev = bank.route.device
    has = torch.tensor([p.meta.get("town") == town for p in bank.procs], dtype=torch.bool, device=dev)
    if not os.path.exists(path) or not bool(has.any()):
        bank.grade = None
        return None
    with h5py.File(os.path.join(H5_DIR, f"{town}.h5"), "r") as f:
        ppm, (ox, oy) = float(f.attrs["pixels_per_meter"]), f.attrs["world_offset_in_meters"]
    org = torch.tensor([p.meta.get("origin", [0.0, 0.0])[:2] for p in bank.procs], dtype=torch.float32, device=dev)
    bank.grade = (torch.from_numpy(np.load(path)).to(dev), float(ox), float(oy), ppm, org, has)
    return bank.grade


def grade_sin(env):
    """(N,) sin(pitch) of the ego (+ uphill) from the road height under the front / rear axle; 0 without a z map."""
    g = attach_grade(env.bank)
    if g is None:
        return torch.zeros_like(env.v)
    z, ox, oy, ppm, org, has = g
    half = 1.25                                        # wheelbase 2.5 m / 2
    c, s_ = torch.cos(env.yaw), torch.sin(env.yaw)
    wx, wy = env.x + org[env.sc, 0], env.y + org[env.sc, 1]
    H, W = z.shape

    def zat(px, py):
        ix = ((px - ox) * ppm).long().clamp(0, W - 1)
        iy = ((py - oy) * ppm).long().clamp(0, H - 1)
        return z[iy, ix]
    slope = ((zat(wx + half * c, wy + half * s_) - zat(wx - half * c, wy - half * s_)) / (2 * half)).clamp(-GRADE_CLIP, GRADE_CLIP)
    return torch.where(has[env.sc], slope / torch.sqrt(1 + slope ** 2), torch.zeros_like(slope))


def window_start(tok):
    """Source frame where the window starts (token "...__0880" or "...__0880+bus..."; 4 Hz source frames)."""
    return int(tok.split("+")[0].rsplit("__", 1)[1])


def select_tokens(data_dir, sources="plant", limit=0):
    """Scenario tokens to load. sources="plant": only windows from the PlanT 2.0 HF dataset (our own walkers_v1
    routes are dropped by route-folder name, SNU windows too); "plant_snu": PlanT + our SNU campus windows;
    "all": everything; "snu": our SNU campus windows only (RL, user 12-06: the PlanT 2.0 logs come from the
    CARLA expert PDM-Lite, which drove the campus worse than the sampling planner; no expert guide there either)."""
    import glob
    from minisim.data import scenario_files
    toks = sorted(scenario_files(data_dir))
    # by route folder: walkers_v1 also has an "Accident" folder, not only "batches"
    if sources in ("plant", "plant_snu"):
        ours = {os.path.basename(d) for d in glob.glob(os.path.join(HERE, "..", "datasets", "walkers_v1", "data", "*", "*"))}
        # a packed dataset (tools/pack_train_data.sh) holds only the selected windows and a PACKED marker
        assert ours or os.path.exists(os.path.join(data_dir, "PACKED")), "walkers_v1 route folders not found"
        toks = [t for t in toks if t.split("__")[1] not in ours and (sources == "plant_snu" or not is_snu(t))]
    if sources == "snu":
        toks = [t for t in toks if is_snu(t)]
    return toks[:limit] if limit else toks
