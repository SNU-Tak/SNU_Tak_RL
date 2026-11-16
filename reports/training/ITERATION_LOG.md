# sim_v1 teacher RL: iteration log

Each round: train -> analyse the log -> change one or two things -> continue. Evaluation: validation routes,
512 windows where the expert drives, deterministic policy, projection on; "replay" = logged agents, "reactive" =
every moving vehicle is an IDM agent. Reference: expert replay 0.952 score / 2.0 % at-fault; BC 60k 0.799 / 7.2 %.

## Round 1: `rl` (started 2026-11-10)
- Init: BC 60k (`bc/last.pt`). PlanT encoder frozen (0.92 M actor parameters trained), actor frozen for 30 PPO
  updates then a 10-update LR ramp.
- PPO: grasp/insertion PolicyFlow config (EWMA 0.941, no KL-adaptive LR, actor 5e-5, critic 1e-3, 16 minibatches,
  1 epoch), gamma 0.99, BC-reference KL 0.1 -> floor 0.01, KL-skip 0.5. 512 envs x 32 decisions, 1500 iterations.
- Reward: DriveRL (collision -1, off-road -2*max(1, v/10), goal +0.5 once, (1/H) * product of overspeed / TTC /
  centreline / curb / comfort / pedestrian) + progress capped at 1.2 x expert pace.
- Diversity: random start 0-7 s, +-0.5 m / +-5 deg / +-20 % speed; 50 % reactive (IDM) envs.
- 60-iteration probe: replay 0.783 / 6.6 % at-fault / 1.6 % off-road; reactive 0.766 / 3.7 % / 1.6 %.
- Result (archived as `r1_critic1e3`, stopped at iteration 134): policy improved, critic did not hold.
  | iter | replay score / at-fault / off-road / progress / goal | reactive score / at-fault / off-road / progress / goal |
  |---|---|---|
  | 50 | 0.769 / 7.8 % / 1.8 % / 0.82 / 45 % | 0.757 / 4.1 % / 2.1 % / 0.79 / 37 % |
  | 100 | 0.805 / 6.1 % / 0.6 % / 0.84 / 47 % | 0.795 / 3.5 % / 0.4 % / 0.81 / 39 % |
  Value loss stayed ~0.001 until iteration 80, then spiked (21 at 86, 63 at 131). Same signature as the earlier
  critic-1e-3 probe; the critic-3e-4 runs were stable. -> critic LR 1e-3 (grasp value) too high here.
- Monitoring gap: the waiter only watched for the unit to end. Added `drivesim/rl_watchdog.sh`: stops the unit when
  the value loss is > 1 on 3 consecutive iterations or the KL > 1 on 5, and wakes the session.

## Round 2: `rl` (from BC 60k again, user's call: no RL checkpoint carried over)
- Change: critic LR 1e-3 -> 3e-4. Init BC 60k (`bc/last.pt`), fresh critic, actor frozen for 30 updates + ramp.
- Everything else as round 1.
- Result (archived as `r2_dones_bug`, stopped by the watchdog at 131): value loss > 1 from ~122.
  | iter | replay | reactive |
  |---|---|---|
  | 50 | 0.788 / 6.6 % / 1.6 % / 0.84 / 47 % | 0.780 / 3.3 % / 1.4 % / 0.81 / 39 % |
  | 100 | 0.760 / 5.1 % / 0.4 % / 0.79 / 39 % | 0.736 / 3.7 % / 0.2 % / 0.75 / 34 % |
- Analysis (Fable agent, verified in code): **bug in our training loop, not a hyper-parameter**. `train_rl.py` passed
  `dones = terminated` only; PolicyFlow expects `dones = terminated | truncated` (isaaclab_wrapper.py:54). At every
  window time-out PolicyFlow already adds gamma*V(s_t) (policyflow.py:323), and GAE then also ran on into the NEXT
  episode's first value (compute_gae, not_dones = 1) -> a feedback loop with gain gamma^(L+1)/(1-gamma) >> 1.
  Critic checkpoints on logged states: V ~10 at iter 50 and ~90 at iter 100 (true return ~1), highest near the window
  end; the value loss rose 75x during the actor freeze (actor LR 0). Every earlier run had the bug: gamma 0.998,
  critic LR 1e-3 and the running normaliser only changed how fast it blew up (the "stable" try5 drifted 1.6 -> 6.4).
  The round-1 conclusion "critic LR 1e-3 too high" was a misread of this. Round-2 eval drop 50 -> 100 is the same
  cause (advantages dominated by time-out TD errors).

## Round 3: `rl` (BC 60k, dones fixed)
- Change: `dones = term | time_out` (train_rl.py, test_plantsim.py). Otherwise as round 2 (critic LR 3e-4).
- Expect: value loss flat at <= ~1e-4 (logged, i.e. MSE <= 1) including during the actor freeze; V ~1-3 on logged
  states and not growing between checkpoints.
- Result (archived as `r3_lr5e5`): **critic fixed** -- value loss flat 2-3e-5 (MSE ~0.3) for all 94 iterations.
  Eval 50: replay 0.779 / 8.6 % / 0.2 % / 0.84 / 45 %; reactive 0.761 / 4.9 % / 0.2 % / 0.80 / 38 %.
  Crashed at 95: every minibatch KL-skipped (KL 0.6-2.5 from ~85, 10-15 of 16 skipped) -> PolicyFlow update() dies
  on `.item()` of its float defaults. With real advantages the actor now moves fast: actor LR 5e-5 too high.

## Round 4: `rl` (BC 60k)
- Change: actor LR 5e-5 -> 2e-5; train_rl survives an all-skipped update (logs it). Otherwise as round 3.
- Result (archived as `r4_lr2e5`, 1500 iterations, 368 min): stable (value loss <= 3e-5, 1 KL-skipped minibatch).
  | iter | replay score / at-fault / off-road / progress / goal | reactive score / at-fault / off-road / progress / goal |
  |---|---|---|
  | 100 | 0.834 / 5.5 % / 0.2 % / 0.87 / 53 % | 0.802 / 3.5 % / 0.2 % / 0.83 / 42 % |
  | 450 | 0.850 / 5.1 % / 0.2 % / 0.88 / 61 % | 0.827 / 3.1 % / 0.6 % / 0.86 / 50 % |
  | 650 | 0.845 / 4.1 % / 0.2 % / 0.87 / 58 % | 0.831 / 2.1 % / 0.4 % / 0.85 / 46 % |
  | **750** | **0.865 / 4.7 % / 0.6 % / 0.90 / 63 %** | **0.842 / 2.5 % / 0.6 % / 0.86 / 52 %** |
  | 1050 | 0.871 / 8.2 % / 1.0 % / 0.94 / 67 % | 0.862 / 5.9 % / 0.4 % / 0.91 / 58 % |
  | 1300 | 0.831 / 9.8 % / 0.2 % / 0.90 / 62 % | 0.786 / 10.0 % / 0.2 % / 0.85 / 47 % |
  | 1500 | 0.851 / 9.2 % / 0.2 % / 0.91 / 64 % | 0.846 / 6.2 % / 0.4 % / 0.88 / 52 % |
- Analysis (Fable agent): training-episode return / at-fault flat from ~iter 400 (1.50 -> 1.54, 12.5 % -> 12.2 %);
  the at-fault rise after ~850 shows only in the deterministic evals = drift along a return-flat direction. The
  reward is near-indifferent to that trade (+0.07 progress/goal vs -0.09 extra collision cost). BC-ref KL coefficient
  sat at the 0.01 floor from iter ~40 (penalty 6e-4 vs policy loss ~4e-3); the knee at ~850 coincides with KL-to-BC
  ~0.04. Exploration std 0.100 -> 0.092 (no collapse); projection interventions 1.5 % -> 1.9 % (more reliance).
- Selection rule (from now on): among checkpoints with reactive at-fault <= 3.0 % and replay at-fault <= 5.5 %, the
  highest mean of replay and reactive score. Round 4 result: **`r4_lr2e5/rl_00750.pt`** (mean 0.853).
- Not applied: Fable also proposed at-fault penalty -1 -> -2; the user asked to keep DriveRL's reward, so this waits
  for the user's decision if round 5 does not hold the at-fault rate.

## Round 5: `rl` (BC 60k)
- Change (user: fix the reward, not the KL anchor): at-fault collision penalty -1 -> -2 (`W_FAULT`, plantsim.py) --
  first deviation from DriveRL's reward; one collision now costs ~3.3 vs ~2.3. BC-ref KL floor stays 0.01.
  900 iterations (`--iters 900`). Otherwise as round 4. (A KL-floor-0.05 variant was started and stopped after a
  few minutes when the user preferred the reward change.)
- Result (archived as `r5_fault2`, stopped at ~500 of 900): no better than round 4 at the same iterations.
  Eval 400: replay 0.817 / 4.7 % / goal 52 %, reactive 0.793 / 3.9 % / goal 42 %; eval 450: replay 0.809 / 3.7 %,
  reactive 0.772 / 4.1 %. The larger collision penalty made it slower (goal 52 % vs 61 % at 400) without fewer
  at-fault collisions.

## Round 6: `rl` (BC 60k, paper-exact DriveRL reward, data `sim_v2`)
- User: "follow the paper exactly". The reward was rebuilt from the paper (values) + the released reference code
  (formulas the paper only names), see the plantsim.py docstring:
  r = h + (1-d)*goal + (1/75) * prod(cross_lane, centerline, curb, comfort, ttc, overspeed).
  h: any new collision while the ego moves (> 0.05 m/s) -1, off-road -2*(1+5*tanh(2v/40)); both terminate.
  goal +0.5 once within 1.5 m of a goal sampled from the expert's future positions (p ~ tau+1).
  TTC: 3 s constant-velocity sweep, (ttc-0.95)/2.05, sticky x0.5 after the first violation; comfort: 6 nuPlan gates,
  0.5 on violation, sticky x0.75 after the first; cross-lane 0.4 on a solid line (new map bit, `sim_v2`; box shrunk
  0.25 m per side for this test, the h5 markings are 0.5-1 m wide); curb / centerline / overspeed as the code.
  Removed: our progress term, the pedestrian term, the projection penalty, start-state noise.
  Added (paper A.1.2 / 2.1.2): front-vehicle braking injection (3 % candidates, 5 %/decision, -10 m/s^2) in training
  envs; scene-consistent insertion of late agents (ego within 5 m / 0.35 rad of the logged pose, no overlap).
- Kept (not paper): BC init + PolicyFlow (user: start from IL), the safety projection in the env (design doc;
  `--no-project` turns it off), random start step within the first 7 s.
- Eval now on all 646 moving validation windows. 900 iterations. Expert replay in this env: return 1.09, goal 98 %,
  q means overspeed 1.00 / cross-lane 0.95 / centerline 0.99 / curb 0.96 / comfort 0.71 / ttc 0.92.
- Result (archived as `r6_paper`, 900 iterations, 229 min): safest so far, slower.
  | iter | replay score / at-fault / progress / goal | reactive score / at-fault / progress / goal |
  |---|---|---|
  | 450 | 0.801 / 1.5 % / 0.81 / 76 % | 0.757 / 2.2 % / 0.78 / 71 % |
  | 600 | 0.796 / 1.5 % / 0.81 / 76 % | 0.767 / 1.9 % / 0.78 / 71 % |
  | **900** | **0.809 / 1.5 % / 0.82 / 78 %** | **0.778 / 2.2 % / 0.79 / 73 %** |
  (646 windows, sim_v2, sampled goals: not directly comparable with rounds 1-5.) Selection rule -> rl_00900.

## Round 7: `runs/sim_v3` (route = planner route, BC retrained)
- Found: in sim_v1/v2 the route was the expert's own driven (smoothed) path, so avoidance manoeuvres were handed to the
  policy; deployment routes come from a lane-graph planner (lane centre lines). sim_v3: route = CARLA planner route
  (`route_original` stitched over frames), expert ego still rebuilt from its driven path. Expert max |lat| from the
  route: median 0.04 m, p95 3.05 m, 8.7 % of windows > 1.5 m (avoidance / lane changes). 18,670 windows, validated.
- Safety projection corridor now follows the ego's lateral offset (a car parked on the route no longer brakes an
  overtaking ego).
- Vehicle: CARLA vehicle.snu.zoox steers the front wheels only (rear 0 deg, max 30 deg) -> keep the kinematic model;
  zoox dimensions / steering mapping belong to the CARLA low-level controller (to measure on flat ground).
- Pipeline: BC from PlanT-Flow v2 on sim_v3 (60k steps), then RL with the round-6 setup (paper reward), 900 its.
- Restarted with (user): 4WS robotaxi -- CARLA vehicle.snu.zoox body 3.63 x 1.90 m, wheelbase 2.50 m, 30 deg max steer;
  as symmetric counter-phase 4WS the box centre moves along its heading (= our kinematic model) and the max curvature
  is 2*tan(30 deg)/2.5 = 0.46 1/m (ActionConfig.curv_scale 0.25 -> 0.46; ego size via plantsim.use_ego_size). In CARLA
  the zoox rear wheels do not steer (max_steer 0) -- the CARLA vehicle needs rear steering enabled before deployment.
  Training data: PlanT 2.0 HF windows only (`--sources plant`, walkers_v1 dropped): 8,911 windows, train 8,501 / val 410.
- Result round 7 (`runs/sim_v3/rl`, 900 iterations, 225 min; value loss <= 1.3e-4, 117 KL-skipped minibatches).
  No checkpoint passes the selection rule (reactive at-fault 3.7-9.9 %). Same 273 moving validation windows,
  projection on (score / at-fault / any collision / off-road / progress / goal):
  | policy | replay | reactive |
  |---|---|---|
  | BC 60k (`sim_v3/bc`) | 0.857 / 3.3 % / 13.2 % / 1.8 % / 0.90 / 85 % | 0.790 / 7.0 % / 10.3 % / 2.6 % / 0.86 / 77 % |
  | RL 300 | 0.834 / 4.4 % / 16.8 % / 0.0 % / 0.86 / 78 % | 0.795 / 5.9 % / 9.2 % / 0.0 % / 0.83 / 72 % |
  | RL 900 | 0.818 / 2.6 % / 18.3 % / 0.0 % / 0.84 / 76 % | 0.786 / 3.7 % / 6.6 % / 0.7 % / 0.81 / 70 % |
  RL halves the reactive at-fault rate and removes off-road, but drives slower (progress 0.90 -> 0.84), so the
  progress-weighted score is below BC on replay -- the same safety-for-speed trade as round 6. Replay "any collision"
  rises (slower ego rear-ended by non-reactive logs). Only 273 eval windows with PlanT-only data: +-1.5 pp is noise.
- GPU handed back to the rack-insertion session (isaaclab-79) after 22:00 at the user's request.
- Coordinate note (for connecting the ROS route_planner): all data and the policy use CARLA's left-handed frame
  (ego frame x forward, y RIGHT); the ROS `map` frame (carla_ros_bridge) is right-handed with y flipped. Planner
  routes must be converted to the CARLA convention (y -> -y) before building the 20-point route observation.
  Traffic is right-hand in all PlanT towns and the SNU map; the first videos looked left-hand only because y was
  drawn upwards (fixed in render_plant.py).

## Round 8: `runs/sim_v3/rl8` (goal-distance shaping + every collision penalised)
- Changes vs round 7 (user decision): potential shaping W_GOALDIST*(phi'-phi), phi = -(route distance to goal)/(start
  distance), sums to 1.0 at the goal; every new collision -1 + terminate (no 0.05 m/s speed gate, any fault). Restart
  from `sim_v3/bc`, everything else as round 7. 900 iterations, 227 min, value loss <= 1.3e-4.
- No checkpoint passes the selection rule (reactive at-fault 4.4-8.1 %). Best mean score: rl_00700 (shipped):
  | policy | replay | reactive |
  |---|---|---|
  | BC 60k | 0.857 / 3.3 % / 13.2 % / 1.8 % / 0.90 / 85 % | 0.790 / 7.0 % / 10.3 % / 2.6 % / 0.86 / 77 % |
  | R7 RL 900 | 0.818 / 2.6 % / 18.3 % / 0.0 % / 0.84 / 76 % | 0.786 / 3.7 % / 6.6 % / 0.7 % / 0.81 / 70 % |
  | R8 RL 700 | 0.856 / 2.2 % / 15.0 % / 0.7 % / 0.88 / 80 % | 0.814 / 4.8 % / 8.4 % / 1.1 % / 0.85 / 74 % |
  Shaping fixed the slowdown (progress 0.88 vs 0.84) and gives the best replay at-fault and reactive score so far, but
  the reactive at-fault rate stalls at ~5 % (vs R7 3.7 %). Contacts are with agents visible for 6-8 s before the hit
  (none < 2 s, scratchpad fail_cause.py), so they are avoidable in principle.

## Sim fix: IDM arc length across log gaps (2026-11-12)
- `plantsim._idm_tables` masked the arc-length step with validity on both ends, so S did not grow across a log gap:
  a reactive agent that re-appeared was put back at its pre-gap position (on the route, 15-21 m behind the expert,
  standing) instead of its logged one ~120 m away. Same-step failures for BC/R7/R8 in the same windows; ~21 % of
  validation windows contain such agents (training reactive envs too). Fixed (mask removed).
- Re-evaluation after the fix (same 273 windows; replay unchanged, reactive score / at-fault / collision / progress):
  BC 0.813 / 4.8 % / 8.1 % / 0.87; R7 RL 900 0.799 / 2.6 % / 5.5 % / 0.83; R8 rl_00600 0.824 / 2.9 % / 7.0 % / 0.85
  (replay 0.840 / 2.2 %) -> passes the selection rule, best passing mean score (0.832); R8 rl_00700 0.835 / 3.3 %
  (just fails reactive).

## Round 9: `runs/sim_v3/rl9` (unit sim_v3_rl9), started 2026-11-12 13:38
- Only change vs round 8: the IDM gap fix above (training reactive envs no longer contain the ghost agents).
  Restart from `sim_v3/bc`, 900 iterations.
- Result round 9 (900 its, 226 min): rl_00600 passes the selection rule and is the best so far
  (replay 0.877 / 2.9 % / 13.2 % / 1.5 % off / prog 0.92 / goal 85 %; reactive 0.847 / 2.9 % / 7.0 % / 1.8 % / 0.88 / 79 %;
  mean 0.862 vs R8 rl_00600 0.832 after the fix). Other evals: reactive at-fault 3.3-4.4 %. Fixing the ghost agents in
  training made RL better, not just the evaluation.

## Round 10 (prepared 2026-11-12, not started): collision penalty > off-road, turning-yield fault rule
- User: off-road (-2(1+5tanh(2v/40)), -6.6 at 36 km/h) outweighed a collision (-1), so RL kept its lane against
  traffic invading it (InvadingTurn / ParkedObstacleTwoWays fails, win189/191/258) instead of moving aside. Now every
  new collision pays `collision_penalty(v) = 2 x offroad_penalty(v)`, v = max speed over the decision, and the
  off-road penalty is halved (OFFROAD_SCALE 0.5): off-road -1 / -2.2 / -3.3, collision -2 / -4.4 / -6.6 at rest /
  18 / 36 km/h. (2x the paper's off-road gave ~-2.0 expected collision cost per training episode > the 1.5 progress
  reward -> slow-driving risk; x0.5 gives ~-1.0.) No projection change (user: RL should learn to slow down by itself).
- Fault judge: a turning ego (|kappa| >= 0.05 1/m) that touches a moving vehicle crossing its path (> 45 deg) is at
  fault (win228: left turn into an oncoming straight car was judged "side, not at fault"). Eval metric only.
- Selection rule adds off-road <= 2.6 % (BC) in both conditions; watch progress (< 0.85 = slowing down).
- Self-check: expert return 1.447, expert collision windows 6.2 %, at-fault 2.1 %.
- Result round 10 (`runs/sim_v3/rl10`, 900 its, started 2026-11-13 06:53, ~227 min): passing checkpoints 350 / 500 / 650;
  best mean rl_00350. Same judge (incl. the turning-yield rule) for R9 rl_00600:
  | policy | replay | reactive |
  |---|---|---|
  | R9 rl_00600 | 0.874 / 3.3 % / 13.2 % / 1.5 % / 0.92 / 85 % | 0.847 / 2.9 % / 7.3 % / 1.8 % / 0.88 / 79 % |
  | R10 rl_00350 | 0.838 / 3.3 % / 15.0 % / 0.7 % / 0.87 / 81 % | 0.830 / 2.9 % / 6.2 % / 1.5 % / 0.87 / 79 % |
  No slowdown (progress 0.85-0.88) and slightly less off-road / reactive collision, but lower score; R9 rl_00600 stays
  the best. The target cases are not fixed: InvadingTurn win189/191 still fail in both conditions (also 258/260).
  Reactive at-fault contacts with oncoming cars 4 -> 2, stopped-car contacts 3 -> 6.

## Sim fix: late-agent insertion (2026-11-13)
- win258 (ParkedObstacleTwoWays): the log keeps only objects in range of the expert, so a parked car in the ego's lane
  appears at t = 2.9 s. The ego lagged its log by > 5 m, so scene-consistent insertion held the car (and the oncoming
  cars) back; the policy saw an empty road, sped up, and the car was inserted 4 m ahead at 18 m/s -> unavoidable hit.
  (Earlier "no contact partner visible < 2 s" used LOG appearance, not sim insertion, and missed this.)
- Fix (`PlantEnv._release`): also insert an agent whose distance to the ego > max(15 m, 3 s x (ego + agent speed)).
  Self-check: held-back agent-steps 231 -> 35.
- Re-evaluation (same 273 windows; old rule -> new rule; score / at-fault / collision / off-road / progress):
  | policy | replay | reactive |
  |---|---|---|
  | R9 rl_00600 | 0.874 / 3.3 % / 13.2 % / 1.5 % / 0.92 -> 0.881 / 2.9 % / 12.5 % / 1.1 % / 0.91 | 0.847 / 2.9 % / 7.3 % / 1.8 % / 0.88 -> 0.844 / 4.8 % / 8.4 % / 1.5 % / 0.89 |
  | R10 rl_00350 | 0.838 / 3.3 % / 15.0 % / 0.7 % / 0.87 -> 0.837 / 3.7 % / 15.4 % / 0.7 % / 0.87 | 0.830 / 2.9 % / 6.2 % / 1.5 % / 0.87 -> 0.828 / 3.7 % / 7.3 % / 1.1 % / 0.87 |
  At-fault contacts with a partner visible in the sim < 2 s: R9 reactive 4/11 -> 0/12, R10 reactive 3/9 -> 0/9.
  Under the corrected env neither checkpoint passes the selection rule (reactive at-fault 4.8 % / 3.7 %): both were
  trained with agents held back (sparser traffic when the ego lags), so they now meet traffic they never trained with.

## Round 11: `runs/sim_v3/rl11` (R10 reward + both sim fixes), 2026-11-13 11:19-15:10 -- INVALID (training stalled)
- 409 of 900 iterations had every mini-batch KL-skipped (iterations 197-609): PolicyFlow's KL-skip `continue`d before
  `actor.update_proximal()`, so after one large step (iteration 196, KL 0.20) the policy stayed > 0.5 KL from the EWMA
  proximal policy and nothing (actor, critic, proximal) ever updated again. Evals 300-500 are identical.
- Best (iter 550): replay 0.861 / 2.9 % / 11.0 % / 1.1 % / 0.90, reactive 0.825 / 3.7 % / 6.2 % / 1.1 % / 0.86; none passes.
- Fix: third_party/policyflow updates the proximal policy on skipped steps too; train_rl.py imports that copy
  (IsaacLab/PolicyFlow, used by the rack-insertion RL, still has the bug). 12-iteration check: 0 all-skipped iterations.
- Timing (12 its, GPU alone): 512 envs 0.262 min/it, 1024 envs 0.475 min/it (1.81x for 2x data).

## Round 12: `runs/sim_v3/rl12` (R10 reward + both sim fixes + dual-clip PPO c=3, KL-skip off), 2026-11-13 15:43-19:48
- 0 stalled iterations (max KL 1.06 once, training continued). Passing: 500 / 600 / 650 / 700 / 750 / 850 / 900.
- Best mean: rl_00600 (0.859): replay 0.873 / 2.2 % / 13.2 % / 0.4 % / 0.89 / 82 %, reactive 0.846 / 2.9 % / 5.1 % / 0.7 % / 0.88 / 79 %.
  Same env (both fixes): R9 rl_00600 0.881 / 2.9 % | 0.844 / 4.8 %, R11 best 0.861 / 2.9 % | 0.825 / 3.7 %.
  -> best checkpoint so far; reactive at-fault stays <= 3.7 % from iteration 300 on.

## Round 13 (`runs/sim_v4`, PlanT + SNU campus data), 2026-11-16 09:58-14:53
- Data: sim_v4 = sim_v3 + 6,140 SNU windows (254 routes on snu_eng_upper v2), --sources plant_snu (15,051 windows).
  BC retrained on sim_v4 (60k steps), RL as round 12 (R10 reward, both sim fixes, dual-clip), 512 envs, 900 its.
- 0 stalled iterations. Passing (PlanT val): 250 / 300 / 450 / 750 / 900. Best mean: rl_00450.
  | policy | PlanT replay | PlanT reactive | SNU replay (118) | SNU reactive (118) |
  |---|---|---|---|---|
  | BC v4 | 0.842 / 2.9 % / 2.9 % off / 0.89 | 0.831 / 4.8 % / 2.9 % / 0.90 | 0.784 / 4.2 % / 1.7 % / 0.83 | 0.778 / 3.4 % / 2.5 % / 0.82 |
  | RL v4 450 | 0.871 / 2.6 % / 0.4 % / 0.89 | 0.857 / 2.9 % / 0.7 % / 0.89 | 0.791 / 5.1 % / 0.0 % / 0.83 | 0.834 / 2.5 % / 0.0 % / 0.85 |
  (score / at-fault / off-road / progress). PlanT results match round 12 (adding SNU data did not hurt); on SNU, RL
  removes off-road and lowers reactive at-fault; replay at-fault 5 -> 6 of 118 windows (noise).
