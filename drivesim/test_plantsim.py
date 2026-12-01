"""CPU self-check of plantsim on CARLA windows:
    cd drivesim && CUDA_VISIBLE_DEVICES="" python test_plantsim.py ../datasets/sim_v2 ../runs/PlanTFlow_s1_1016_1354/last.ckpt [N]
observation layout, checkpoint loading (new layers start at zero effect), DriveRL reward pieces on crafted inputs
(sticky TTC / comfort, off-road scale), expert replay through the 5 Hz env (no collision penalty in >= 90 % of the
windows, goal paid at most once, positive return; per-term q means printed), hard-event step reward, insertion +
front-vehicle braking, reactive agents, one BC step, one PolicyFlow PPO iteration."""
import copy
import sys

import torch
import torch.nn.functional as F

import plantsim as P  # noqa: I001  (first: provides the isaaclab stand-in)
from minisim import SimConfig
from minisim.data import load_subset, scenario_files
from policyflow_torch.agents import PolicyFlow
from policyflow_torch.storage import ReplayBuffer

data, ckpt = sys.argv[1], sys.argv[2]
torch.manual_seed(0)
cfg = SimConfig()
N = int(sys.argv[3]) if len(sys.argv) > 3 else 96
toks = sorted(scenario_files(data))
toks = [toks[i] for i in torch.randperm(len(toks), generator=torch.Generator().manual_seed(0))[:N].sort().values]
bank = load_subset(data, toks, cfg, verbose=False)
S = bank.S

# --- observation at the logged start: route starts 2.5 m ahead on the ego's own path
sc, t = torch.arange(S), torch.zeros(S, dtype=torch.long)
obs = P.logged_obs(bank, sc, t)
assert obs.shape == (S, P.OBS_DIM)
ego, route, rays, objs, hist, key = P.split_obs(obs)
# 20 points 1 m apart along the route, starting ahead of the ego (planner route: the ego may sit beside it)
gap = torch.linalg.norm(route[:, 1:] - route[:, :-1], dim=-1)
assert (gap - 1.0).abs().max() < 0.1 and (route[:, 0, 0] > 0.5).all(), (gap.min(), gap.max(), route[:, 0])
assert ((objs[..., 0] == 0) | (objs[..., 0] >= 1)).all() and (rays >= 0).all() and (rays <= 30).all()
bev = P.bev_classes(bank, sc, *bank.ego_log[sc, 0, :3].unbind(-1))
assert bev.shape == (S, P.BEV_PX, P.BEV_PX)
on_road = (bev[:, 62:66, 62:66] > 0).flatten(1).float().mean(1)          # the ego stands on road / markings
assert (on_road > 0.5).float().mean() >= 0.95, on_road
assert (P.BEV_SOURCE(key) == bev).all()
assert (hist[:, -1] == 1).all() and (hist[:, -2] >= 0).all()
print("bev ok: road under the ego in", round(float((on_road > 0.5).float().mean()), 3), "of the windows")
print("obs ok:", int((objs[..., 0] > 0).sum(1).float().mean()), "objects per window on average")

# --- checkpoint: new ego-speed / destination layers start with zero effect
actor = P.make_actor("cpu", ckpt)
actor.eval()
c1 = actor.model["condition"](obs)
o2 = obs.clone()
o2[:, 0] += 5.0
o2[:, 2] = 3.0
h0 = P.CRITIC_DIM - P.HIST_DIM
o2[:, h0:P.CRITIC_DIM] = torch.randn(S, P.HIST_DIM)
assert torch.allclose(c1, actor.model["condition"](o2), atol=1e-5)
print("checkpoint ok")

# --- reward pieces on crafted sequences
f, b_ = torch.tensor, torch.zeros(1, dtype=torch.bool)
out, flag = [], b_
for ttc in (3.5, 2.0, 0.5, 3.5, 3.5):                         # ttc sticky x 0.5 from the decision after ttc <= 0.95
    q, flag = P.sticky(((f([ttc]) - P.TTC_MIN) / (P.TTC_HORIZON - P.TTC_MIN)).clamp(0, 1), flag, f([ttc]) <= P.TTC_MIN,
                       P.STICKY_TTC)
    out.append(round(float(q), 4))
assert out == [1.0, round(1.05 / 2.05, 4), 0.0, 0.5, 0.5], out
out, flag = [], b_
for a in (0.0, 0.5, 3.0, 0.0, 0.0):                           # one decision at 3 m/s^2 (> 2.4) -> 0.5, then x 0.75
    z = torch.zeros(1)
    ok = P.comfort_ok(f([a]), z, z, z, z, z)
    q, flag = P.sticky(torch.where(ok, 1.0, P.Q_COMFORT), flag, ~ok, P.STICKY_COMFORT)
    out.append(float(q))
assert out == [1.0, 1.0, 0.5, 0.75, 0.75], out
z = torch.zeros(1)
assert not P.comfort_ok(z, z, f([5.0]), z, z, z) and not P.comfort_ok(z, z, f([4.0]), f([7.5]), z, z)
assert P.comfort_ok(z, z, f([float("nan")]), f([float("nan")]), z, f([float("nan")]))
assert abs(float(P.offroad_penalty(f([0.0]))) + 1.0) < 1e-6 and float(P.offroad_penalty(f([40.0]))) < -5.8
assert torch.allclose(P.collision_penalty(f([0.0, 10.0])), 2 * P.offroad_penalty(f([0.0, 10.0])))
print("reward pieces ok")

# --- expert through the 5 Hz env: decisions held 0.2 s, so not exact, but clean and goal-reaching
env = P.PlantEnv(bank, cfg, num_envs=S, project=True)
env.reset(torch.arange(S))
ret, alive, eps = torch.zeros(S), torch.ones(S, dtype=torch.bool), {}
pays, qs = torch.zeros(S), {}
hist_err = stop_err = 0.0
while bool(alive.any()):
    _, r, term, info = env.step(P.expert_u(bank, env.sc, env.t, cfg))
    for k, v in env.last_q.items():
        qs.setdefault(k, []).append(v[alive & ~term])
    pays += (alive & ~term & (r >= P.W_GOAL)).float()
    ret += r * alive
    if "episodes" in info:
        e = info["episodes"]
        first = alive[e["env_index"]]
        for k, v in e.items():
            eps.setdefault(k, []).append(v[first])
        alive[e["env_index"][first]] = False
    m_ = alive & (env.t >= 10) & (env.t < bank.T - 2)             # env history = the log's, while replaying
    if bool(m_.any()):
        hl = P.hist_from_log(bank, env.sc, env.t, cfg)
        hist_err = max(hist_err, float((env.hist[:, 0:3 * P.N_HIST:3] - hl[:, 0:3 * P.N_HIST:3]).abs()[m_].mean()))
        stop_err = max(stop_err, float((env.hist[:, -2] - hl[:, -2]).abs()[m_].mean()))
ep = {k: torch.cat(v) for k, v in eps.items()}
print(f"history vs log while replaying: speed {hist_err:.3f} m/s, time stopped {stop_err:.3f} s (mean abs, worst step)")
assert hist_err < 0.3 and stop_err < 0.5
coll_pen = ep["collision"] > 0                               # every collision pays collision_penalty (<= -4)
print({k: round(float(v.mean()), 3) for k, v in ep.items() if k not in ("env_index", "scenario")},
      "return", round(float(ret.mean()), 3), "collision-penalty windows", round(float(coll_pen.float().mean()), 3))
print("expert q means:", {k: round(float(torch.cat(v).mean()), 3) for k, v in qs.items()},
      "| q < 1 rate:", {k: round(float((torch.cat(v) < 1).float().mean()), 3) for k, v in qs.items()})
assert (~coll_pen).float().mean() >= 0.9 and ep["offroad"].mean() <= 0.1, ep
assert pays.max() <= 1 and ep["goal"].mean() >= 0.7 and ret.mean() > 0 and ep["interventions"].mean() < 0.2

# --- hard events (DriveRL): full throttle crashes; the step that ends the episode pays -1 / -2 (1 + 5 tanh(..))
env = P.PlantEnv(bank, cfg, num_envs=S, project=False)
env.reset(torch.arange(S))
alive, pen = torch.ones(S, dtype=torch.bool), []
while bool(alive.any()):
    _, r, term, info = env.step(torch.tensor([[1.0, 0.0]]).expand(S, 2))
    pen += r[term & alive].tolist()
    if "episodes" in info:
        e = info["episodes"]
        alive[e["env_index"][alive[e["env_index"]]]] = False
assert pen and max(pen) <= -1.0 + 1e-5, pen
print("hard-event penalty ok:", len(pen), "crashes, max step reward", round(max(pen), 3))

# --- insertion + front-vehicle braking (every candidate forced): agent states stay finite, braking happens
env = P.PlantEnv(bank, cfg, num_envs=S, project=True, randomize=True, reactive_frac=0.5)
env.reset(torch.arange(S))
ag0, _ = env.agent_state()
c, s_ = torch.cos(env.yaw)[:, None], torch.sin(env.yaw)[:, None]
dx, dy = ag0[..., 0] - env.x[:, None], ag0[..., 1] - env.y[:, None]
env.brk_cand = env.released & (bank.agents_type[env.sc] == 0) & (dx * c + dy * s_ > 0) & \
    ((-dx * s_ + dy * c).abs() < P.BRAKE_LAT)
braked, held, rel = 0, 0, 0
for _ in range(40):
    before = env.released.clone()
    env.step(P.expert_u(bank, env.sc, env.t, cfg))
    braked += int(env.brk_on.sum())
    _, lv = P.logged_agents(bank, env.sc, env.t)
    held += int((lv & ~env.released).sum())
    rel += int((env.released & ~before).sum())
    ag, av = env.agent_state()
    assert torch.isfinite(ag[av]).all() and torch.isfinite(env.idm_s).all() and torch.isfinite(env.idm_v).all()
assert braked > 0 and (env.t_start <= 70).all()
print(f"insertion / braking ok: braking agent-steps {braked}, held-back agent-steps {held}, releases {rel}")

# --- ours (2026-11-26): stay-stopped front brakes -> blocked -> pass window; slow penalty; sidewalk walkers ignored
P.BRAKE_TRIG, P.BRAKE_STAY, trig0, stay0 = 1.0, 1.0, P.BRAKE_TRIG, P.BRAKE_STAY
crawl0, P.BRAKE_CRAWL = P.BRAKE_CRAWL, 0.0                      # this check: stop-and-stay only
env = P.PlantEnv(bank, cfg, num_envs=S, project=True, randomize=True, reactive_frac=0.0)
env.reset(torch.arange(S))
ag0, _ = env.agent_state()
c, s_ = torch.cos(env.yaw)[:, None], torch.sin(env.yaw)[:, None]
dx, dy = ag0[..., 0] - env.x[:, None], ag0[..., 1] - env.y[:, None]
env.brk_cand = env.released & (bank.agents_type[env.sc] == 0) & (dx * c + dy * s_ > 0) & \
    ((-dx * s_ + dy * c).abs() < P.BRAKE_LAT)
brake = torch.tensor([[-1.0, 0.0]]).expand(S, 2)
alive, opened, r_slow = torch.ones(S, dtype=torch.bool), torch.zeros(S, dtype=torch.bool), []
for _ in range(60):                                     # 12 s holding the brake
    _, r, term, info = env.step(brake)
    if "episodes" in info:
        alive[info["episodes"]["env_index"]] = False
    opened |= alive & (env.pass_t == P.PASS_T)
    assert ((env.block_t >= P.BLOCK_WAIT) <= (env.pass_t == P.PASS_T)).all()
    late = alive & (env.slow_t >= P.SLOW_HOLD) & (env.v < 0.01) & ~env.goal
    r_slow += r[late].tolist()
assert env.brk_stay.any() and (env.idm_v[env.brk_stay & env.brk_on] < 1e-3).all(), "stay-stopped brakes moved"
assert r_slow and max(r_slow) <= 1.0 / env.H - 0.99 * P.W_SLOW + 1e-6, max(r_slow, default=None)
# restart: a stopped ego behind a vehicle standing > RESTART_GAP away (or leaving) is penalised after RESTART_HOLD
env.restart_t[:] = 0.0
keep = alive.clone()
for _ in range(6):                                      # 1.2 s > RESTART_HOLD
    _, r, _, info = env.step(brake)
    if "episodes" in info:
        keep[info["episodes"]["env_index"]] = False
    (gap_, _), _, (k_, vl_) = P.corridor(env)
    typ_ = bank.agents_type[env.sc].gather(1, k_[:, None])[:, 0]
    keep &= (env.v < 0.3) & (gap_ < P.BLOCK_DIST) & (typ_ == 0) & ((vl_ > P.RESTART_V) | (gap_ > P.RESTART_GAP)) & ~env.goal
assert keep.any(), "no stuck-behind-a-queue env in the test windows"
assert (env.restart_t[keep] >= P.RESTART_HOLD - 1e-6).all() and (r[keep] <= 1.0 / env.H - 0.99 * P.W_RESTART + 1e-6).all()
(gap, _), _, (k, vlead) = P.corridor(env)
ag, av = env.agent_state()
ped_lead = (gap < 1e3) & (bank.agents_type[env.sc].gather(1, k[:, None])[:, 0] == 1)
lx, ly = ag[..., 0].gather(1, k[:, None])[:, 0], ag[..., 1].gather(1, k[:, None])[:, 0]
on_road = P.drivable_at(bank, env.sc, lx[:, None], ly[:, None])[:, 0]
spd = torch.hypot(ag[..., 3], ag[..., 4]).gather(1, k[:, None])[:, 0]
assert (~ped_lead | on_road | (spd > 0.3)).all(), "a still walker off the road counted as in the way"
(gcore, _), _, _ = P.corridor(env, core=True)
assert (gcore >= gap).all(), "the projection's core corridor must be a subset of the body corridor"
P.BRAKE_TRIG, P.BRAKE_STAY = trig0, stay0
P.BRAKE_CRAWL = crawl0
print(f"pass / slow / restart ok: pass window opened in {int(opened.sum())} envs, {len(r_slow)} slow-penalised decisions, "
      f"{int(keep.sum())} envs restart-penalised")

# --- starts from rest (reactive envs only)
env = P.PlantEnv(bank, cfg, num_envs=S, randomize=True, reactive_frac=1.0, rest_frac=1.0)
env.reset(torch.arange(S))
m = env.reactive                                    # log-replay hard scenes (+cross/+onc/+busgo/+xcar) never rest-start
assert m.any() and (env.v[m] == 0).all() and (env.hist[m, -2] <= 5.0).all() and (env.hist[m, 0:3 * P.N_HIST] == 0).all()
print("rest starts ok")
co = env._obs_dict()["critic_observations"]
assert co.shape == (S, P.CRITIC_OBS_DIM) and torch.isfinite(co).all()
pr = co[:, P.OBS_DIM:]
assert (pr[:, 0] == m.float()).all() and ((pr[:, 1] > 0) & (pr[:, 1] <= 1)).all()     # reactive flag; time left
critic0 = P.make_critic("cpu", actor)
assert all(not p_.requires_grad for p_ in critic0.bev.parameters()), "bev not frozen"
assert critic0(co).squeeze(-1).shape == (S,), critic0(co).shape
na = 9 + len(P.Q_KEYS) + 4 + P.RAW_DIM + 3 + P.N_SOLID_RAY + 2 * len(P.PRIV_T) + 2 * len(P.PRIV_ROUTE)
per = 3 * len(P.PRIV_T) + 6
ag1 = pr[:, na:na + P.PRIV_AG * per].view(pr.shape[0], P.PRIV_AG, per)[..., 3 * P.PRIV_T.index(1.0) + 2]   # valid flag at +1 s
q0 = pr[:, 9:9 + len(P.Q_KEYS)]
assert ((q0 >= 0) & (q0 <= 1)).all()
print("privileged critic ok:", P.PRIV_DIM, "privileged dims,", round(float(ag1.sum(1).mean()), 1), "agents with a 1 s future on average")

# --- reactive agents: an IDM vehicle never drives into a stopped ego
env = P.PlantEnv(bank, cfg, num_envs=S, project=False, randomize=True, reactive_frac=1.0, front_brake=False)
env.reset(torch.arange(S))
hits_from_behind = 0
for _ in range(40):                                        # ego brakes to a stop and stays
    _, _, term, info = env.step(torch.tensor([[-1.0, 0.0]]).expand(S, 2))
    hits_from_behind += int(env.flag["collision"].sum() - env.flag["at_fault"].sum())
assert (env.t_start <= 70).all() and (env.reactive == ~env.log_only[env.sc]).all()   # log-replay hard scenes stay replay
ag, av = env.agent_state()
assert torch.isfinite(ag[av]).all()
print("reactive ok: non-fault contacts with a stopped ego:", hits_from_behind,
      "| replay for the same windows:", end=" ")
env2 = P.PlantEnv(bank, cfg, num_envs=S, project=False, randomize=False, reactive_frac=0.0)
env2.reset(torch.arange(S))
h2 = 0
for _ in range(40):
    env2.step(torch.tensor([[-1.0, 0.0]]).expand(S, 2))
    h2 += int(env2.flag["collision"].sum() - env2.flag["at_fault"].sum())
print(h2)
assert hits_from_behind < h2 or h2 == 0, (hits_from_behind, h2)

# --- one BC step decreases the loss on a fixed batch
m = actor.model
actor.train()
opt = torch.optim.Adam([p for n, p in m.named_parameters() if not n.startswith("variance")], lr=3e-4)
x1 = P.expert_u(bank, sc, t + 20, cfg)
o = P.logged_obs(bank, sc, t + 20)
x0, tt = torch.randn_like(x1), torch.rand(S)
L = []
for _ in range(5):
    loss = F.mse_loss(m["flow"]((1 - tt[:, None]) * x0 + tt[:, None] * x1, tt, m["condition"](o)), x1 - x0)
    opt.zero_grad(); loss.backward(); opt.step(); L.append(loss.item())
assert L[-1] < L[0], L
print("bc ok", [round(x, 3) for x in L])

# --- one PolicyFlow iteration
E, R = 8, 4
env = P.PlantEnv(bank, cfg, num_envs=E)
rb = ReplayBuffer(memory_size=R, num_envs=E, device="cpu")
agent = PolicyFlow(models={"actor": actor, "critic": P.make_critic("cpu", actor)}, replay_buffer=rb, device="cpu",
                   cfg={"learning_rate": 3e-5, "mini_batches": 2, "learning_epochs": 1, "action_clip": 0.0,
                        "bc_ref_kl_coef0": 1.0, "bc_ref_kl_min": 0.05})
agent.init_replay_buffer(P.CRITIC_OBS_DIM, P.OBS_DIM, 2)
agent.set_bc_ref_model(copy.deepcopy(actor))
obs, info = env.reset()
for _ in range(R):
    with torch.inference_mode():
        u, ai = agent.draw_actions(obs, info)
        nobs, r, term, info = env.step(u)
        agent.process_transition(observations_dict=obs, environement_info=info, actions=u, rewards=r.clone(),
                                 next_observations_dict=nobs, dones=term | (info["time_outs"] > 0), actions_info=ai)
    obs = nobs
stats = agent.update()
print("ppo ok", {k: round(float(v), 4) for k, v in stats.items() if isinstance(v, (int, float)) or torch.is_tensor(v)})

# --- deploy alignment on SNU windows: h5_bank (what a deploy node reads) gives the training rays / BEV; buses stay
# off the logged ego; no positive accel at the actuation ceiling
snu = [t_ for t_ in sorted(scenario_files(data)) if P.is_snu(t_)][::500][:8]
if snu:
    sb = load_subset(data, snu, cfg, verbose=False)
    P.use_ego_size(sb)
    m = P.h5_bank("snu_eng_upper")
    s8 = torch.arange(sb.S)
    x, y, yaw = sb.ego_log[s8, 0, :3].unbind(-1)
    org = torch.tensor([p.meta["origin"][:2] for p in sb.procs], dtype=torch.float32)
    z8 = torch.zeros(sb.S, dtype=torch.long)
    ray_tr = P.raycast(sb, s8, x, y, yaw, P.N_RAY, P.RAY_SAMPLES)
    ray_h5 = P.raycast(m, z8, x + org[:, 0], y + org[:, 1], yaw, P.N_RAY, P.RAY_SAMPLES)
    bev_ok = (P.bev_classes(sb, s8, x, y, yaw) == P.bev_classes(m, z8, x + org[:, 0], y + org[:, 1], yaw)).float().mean()
    ray_ok = ((ray_tr - ray_h5).abs() < 1e-4).float().mean()
    assert ray_ok > 0.99 and bev_ok > 0.99, (ray_ok, bev_ok)
    nb = P.snu_buses(sb, frac=1.0)
    big = sb.agents_size[..., 0] > 11
    from minisim.geometry import obb_overlap
    e = sb.ego_log
    hit = obb_overlap(e[:, None, :, 0], e[:, None, :, 1], e[:, None, :, 2], sb.ego_size[:, 0, None, None],
                      sb.ego_size[:, 1, None, None], sb.agents[..., 0], sb.agents[..., 1], sb.agents[..., 2],
                      sb.agents_size[..., 0, None], sb.agents_size[..., 1, None]) & sb.agents_valid & big[..., None]
    assert not hit.any()
    env = P.PlantEnv(sb, cfg, num_envs=sb.S)
    env.reset()
    env.v[:] = P.V_MAX_FACTOR * sb.speed_limit[env.sc] + 0.05
    v_before = env.v.clone()
    env.step(torch.tensor([[1.0, 0.0]]).repeat(sb.S, 1))
    assert (env.v <= v_before + 1e-4).all(), (env.v - v_before)
    # chain model vs the CARLA measurements (2026-11-25): time to 0.2 m/s from rest, accel ceiling
    env = P.PlantEnv(sb, cfg, num_envs=sb.S, chain=True)
    for a_cmd, t_meas in ((0.5, 0.75), (1.0, 0.50), (2.0, 0.35)):
        env.reset()
        env.v[:], env.a_real[:], env.launch_t[:] = 0.0, 0.0, 0.0
        tt, t02 = 0.0, None
        while t02 is None and tt < 3.0:
            env.step(torch.tensor([[a_cmd / 8, 0.0]]).repeat(sb.S, 1))
            tt += 0.2
            if (env.v > 0.2).float().mean() > 0.5:
                t02 = tt
        assert t02 is not None and abs(t02 - t_meas) <= 0.3, (a_cmd, t02, t_meas)   # 0.2 s decision grid
    env.reset()
    v0 = env.v.clone()
    env.step(torch.tensor([[1.0, 0.0]]).repeat(sb.S, 1))
    moving = v0 > 1.0
    assert ((env.v - v0)[moving] / 0.2 <= P.CHAIN["a_max"] + 1e-3).all()
    # 2026-12-01 dynamics check: a command <= -5 is a full brake (CARLA: -2.94 m/s in the first 0.4 s), and the
    # curvature follows with tau_k (first decision after a step: 1 - e-ish of the commanded yaw change)
    env.reset()
    env.v[:], env.a_real[:], env.k_real[:] = 8.0, 0.0, 0.0
    v0, yaw0 = env.v.clone(), env.yaw.clone()
    env.step(torch.tensor([[-5.5 / 8, 0.2]]).repeat(sb.S, 1))
    env.step(torch.tensor([[-5.5 / 8, 0.2]]).repeat(sb.S, 1))
    dv = (env.v - v0).median()                                                  # (an env may have been reset)
    assert -3.2 < dv < -2.7, dv
    assert env.k_real.median() > 0.95 * 0.2 * P.CHAIN["k_gain_slow"], env.k_real            # caught up after 0.4 s
    print(f"deploy alignment ok: rays {ray_ok:.4f} bev {bev_ok:.4f} equal to h5_bank; {nb} buses in {sb.S} SNU windows")
print("plantsim self-check OK")
