"""Sixteen checks on MiniSim behavior.

The checks cover the 271-dimensional observation, motion equations, nuPlan-based at-fault
rule ordering, and reconstruction of logged trajectories from recovered expert actions.

    python -m pytest -q tests
"""
import math

import numpy as np
import pytest
import torch

from minisim import ActorCritic, SimConfig, VecEnv, obs_dim
from minisim.bc import build_dataset
from minisim.geometry import box_corners, obb_overlap, project_to_route, resample_polyline, wrap_angle
from minisim.judges import collision_judge, offroad_judge, score
from minisim.obs import AGENT_FEATS
from minisim.rollout import expert_policy, run_episodes


# ----------------------------------------------------------------- 1-3 configuration
def test_observation_layout_is_271(cfg):
    oc = cfg.obs
    speed, route = 1, 2 * len(oc.route_offsets) + 2 + 1
    goal, agents, rays = 3, oc.num_agents * AGENT_FEATS, oc.num_rays
    assert (speed, route, goal, agents, rays) == (1, 27, 3, 208, 32)
    assert speed + route + goal + agents + rays == 271 == obs_dim(cfg)
    assert AGENT_FEATS == 13
    assert len(oc.route_offsets) == 12
    assert (oc.route_offsets[0], oc.route_offsets[-1]) == (2.0, 50.0)
    assert (oc.num_agents, oc.agent_radius, oc.num_rays) == (16, 60.0, 32)


def test_ray_samples_dense_near_and_coarse_far(cfg):
    gaps = np.diff((0.0,) + tuple(cfg.obs.ray_samples))
    assert gaps[:8].max() == 0.5          # 0.5 m apart out to 4 m
    assert gaps.max() == 4.0              # and never more than 4 m apart
    assert cfg.obs.ray_samples[-1] == 30.0
    assert np.all(gaps > 0)


def test_sim_config_survives_a_round_trip():
    a = SimConfig()
    b = SimConfig.from_dict(a.to_dict())
    assert b.to_dict() == a.to_dict()
    assert (b.action.accel_scale, b.action.curv_scale, b.dt, b.action.v_max) == (8.0, 0.46, 0.1, 30.0)
    r = b.reward
    assert (r.progress, r.collision, r.offroad, r.lateral, r.lateral_free, r.comfort) == \
           (0.1, -10.0, -10.0, -0.05, 1.0, -0.02)
    assert r.terminate_on_collision and r.terminate_on_offroad
    assert tuple(b.obs.ray_samples) == tuple(a.obs.ray_samples)


# ----------------------------------------------------------------- 4-6 geometry
def test_box_corners_front_first():
    c = box_corners(0.0, 0.0, 0.0, 4.0, 2.0)
    assert c.shape == (4, 2)
    assert torch.allclose(c, torch.tensor([[2.0, 1.0], [2.0, -1.0], [-2.0, -1.0], [-2.0, 1.0]]))
    # a quarter turn sends the front bumper to +y
    c = box_corners(1.0, 1.0, math.pi / 2, 4.0, 2.0)
    assert torch.allclose(c[:2].mean(0), torch.tensor([1.0, 3.0]), atol=1e-5)


def test_obb_overlap_cases():
    t = lambda v: torch.tensor(float(v))
    # two 4x2 boxes 3 m apart along x overlap; 5 m apart they do not
    assert bool(obb_overlap(t(0), t(0), t(0), t(4), t(2), t(3), t(0), t(0), t(4), t(2)))
    assert not bool(obb_overlap(t(0), t(0), t(0), t(4), t(2), t(5), t(0), t(0), t(4), t(2)))
    # side by side, 2.5 m apart in y: no overlap until one turns across
    assert not bool(obb_overlap(t(0), t(0), t(0), t(4), t(2), t(0), t(2.5), t(0), t(4), t(2)))
    assert bool(obb_overlap(t(0), t(0), t(0), t(4), t(2), t(0), t(2.5), t(math.pi / 2), t(4), t(2)))
    assert wrap_angle(torch.tensor(3 * math.pi)).abs().item() == pytest.approx(math.pi, abs=1e-5)


def test_project_to_route_recovers_arclength_and_offset():
    line = np.stack([np.arange(0.0, 50.0, 0.5), np.zeros(100)], 1)
    rs = resample_polyline(line, 0.5)
    assert np.allclose(np.linalg.norm(np.diff(rs, axis=0), axis=1), 0.5, atol=1e-6)
    route = torch.tensor(rs, dtype=torch.float32)[None]
    ln = torch.tensor([rs.shape[0]])
    sc = torch.tensor([0])
    s, lat, yaw = project_to_route(route, ln, sc, torch.tensor([12.3]), torch.tensor([1.5]), 0.5)
    assert float(s) == pytest.approx(12.3, abs=0.02)
    assert float(lat) == pytest.approx(1.5, abs=1e-3)     # positive to the left
    assert float(yaw) == pytest.approx(0.0, abs=1e-5)


# ----------------------------------------------------------------- 7-9 the step and the expert
def test_motion_model_matches_equations(bank, cfg):
    env = VecEnv(bank, cfg, num_envs=1, scenario_ids=[0], auto_reset=False)
    env.reset([0])
    x, y, yaw, v = (float(getattr(env, k)[0]) for k in ("x", "y", "yaw", "v"))
    u = torch.tensor([[0.5, -0.4]])                       # normalised action
    env.step(u)
    a, k = 0.5 * cfg.action.accel_scale, -0.4 * cfg.action.curv_scale
    dt = cfg.dt
    v2 = min(max(v + a * dt, 0.0), cfg.action.v_max)
    d = 0.5 * (v + v2) * dt
    assert float(env.v[0]) == pytest.approx(v2, abs=1e-5)
    assert float(env.x[0]) == pytest.approx(x + d * math.cos(yaw + 0.5 * k * d), abs=1e-4)
    assert float(env.y[0]) == pytest.approx(y + d * math.sin(yaw + 0.5 * k * d), abs=1e-4)
    assert float(env.yaw[0]) == pytest.approx(yaw + k * d, abs=1e-5)


def test_expert_actions_replay_back_onto_the_log(bank, cfg, ids):
    """The actions are recovered from the log by inverting the step; replaying them must return."""
    res = run_episodes(bank, expert_policy, ids, cfg)
    assert float(np.median(res["ade"])) < 0.10
    assert float(np.max(res["ade"])) < 0.50
    assert res["progress_ratio"].mean() > 0.99
    assert res["at_fault"].sum() == 0 and res["offroad"].sum() == 0


def test_log_replay_triggers_no_judge(bank, cfg, ids):
    """The synthetic expert logs are generated to avoid collisions and off-road states."""
    res = run_episodes(bank, expert_policy, ids, cfg, reset_every=1)
    assert res["at_fault"].sum() == 0
    assert res["offroad"].sum() == 0
    assert res["collision"].sum() == 0
    assert float(res["ade"].mean()) < 0.05


# ----------------------------------------------------------------- 10-12 the judges
def test_offroad_is_flagged_outside_the_drivable_area(bank, cfg):
    sc = torch.tensor([0])
    p = bank.procs[0]
    x, y, yaw = (torch.tensor([float(p.ego_kin[0, i])]) for i in range(3))
    L, W = bank.ego_size[sc, 0], bank.ego_size[sc, 1]
    assert not bool(offroad_judge(bank, sc, x, y, yaw, L, W)[0])
    # push it sideways off the road, normal to its heading
    n = yaw + math.pi / 2
    far = 30.0
    assert bool(offroad_judge(bank, sc, x + far * torch.cos(n), y + far * torch.sin(n),
                              yaw, L, W)[0])


def test_not_at_fault_when_hit_from_behind(judge_bank, cfg):
    """Rule 2: the other agent behind the ego is not the ego's fault, even while moving."""
    bank = judge_bank
    sc = torch.tensor([0])
    el, ew = float(bank.ego_size[0, 0]), float(bank.ego_size[0, 1])
    x, y, yaw = torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0])
    bank.agents[0, 0, 0] = torch.tensor([-el * 0.6, 0.0, 0.0, 12.0, 0.0])
    bank.agents_valid[0, 0, 0] = True
    bank.agents_size[0, 0] = torch.tensor([el, ew])
    bank.agents_type[0, 0] = 0
    coll, fault = collision_judge(bank, sc, x, y, yaw, torch.tensor([8.0]), torch.tensor([0.0]),
                                  torch.tensor([0]), cfg, off_road=torch.tensor([False]))
    assert bool(coll[0]) and not bool(fault[0])


def test_at_fault_when_the_front_bumper_hits_a_stopped_car(judge_bank, cfg):
    """Rule 1: the other agent is stopped, so the contact is the ego's fault."""
    bank = judge_bank
    sc = torch.tensor([0])
    el, ew = float(bank.ego_size[0, 0]), float(bank.ego_size[0, 1])
    x, y, yaw = torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0])
    bank.agents[0, 0, 0] = torch.tensor([el * 0.8, 0.0, 0.0, 0.0, 0.0])
    bank.agents_valid[0, 0, 0] = True
    bank.agents_size[0, 0] = torch.tensor([el, ew])
    bank.agents_type[0, 0] = 0
    coll, fault = collision_judge(bank, sc, x, y, yaw, torch.tensor([9.0]), torch.tensor([0.0]),
                                  torch.tensor([0]), cfg, off_road=torch.tensor([False]))
    assert bool(coll[0]) and bool(fault[0])
    # but a stopped ego is never at fault
    coll, fault = collision_judge(bank, sc, x, y, yaw, torch.tensor([0.0]), torch.tensor([0.0]),
                                  torch.tensor([0]), cfg, off_road=torch.tensor([False]))
    assert bool(coll[0]) and not bool(fault[0])


# ----------------------------------------------------------------- 13-15 reward, score, episodes
def test_reward_matches_definition(bank, cfg):
    env = VecEnv(bank, cfg, num_envs=1, scenario_ids=[0], auto_reset=False)
    env.reset([0])
    s0, u = float(env.s[0]), torch.tensor([[0.2, 0.0]])
    _, r, _, _ = env.step(u)
    rc = cfg.reward
    ds = min(float(env.s[0]), float(bank.expert_s_end[0])) - min(s0, float(bank.expert_s_end[0]))
    expect = (rc.progress * max(ds, 0.0)
              + rc.lateral * max(abs(float(env.lat[0])) - rc.lateral_free, 0.0) * cfg.dt
              + rc.comfort * float((u ** 2).sum()))
    assert float(r[0]) == pytest.approx(expect, abs=2e-4)


def test_score_is_zero_after_a_failure():
    af = torch.tensor([True, False, False])
    off = torch.tensor([False, True, False])
    pr = torch.tensor([0.9, 0.9, 0.8])
    assert torch.allclose(score(af, off, pr), torch.tensor([0.0, 0.0, 0.8]))


def test_episode_ends_at_the_first_failure(bank, cfg):
    """Full throttle and hard steering: whatever fails must stop there, and say which step."""
    env = VecEnv(bank, cfg, num_envs=bank.S, scenario_ids=np.arange(bank.S), auto_reset=False)
    env.reset(np.arange(bank.S))
    u = torch.zeros(bank.S, 2)
    u[:, 0] = 1.0
    u[:, 1] = 1.0
    ended = {}
    for step in range(1, bank.T + 1):
        if not bool(env.alive.any()):
            break
        _, _, done, info = env.step(u)
        if "episode" in info:
            ep = info["episode"]
            for j, n, af, off, sr in zip(ep["env_index"].tolist(), ep["length"].tolist(),
                                         ep["at_fault"].tolist(), ep["offroad"].tolist(),
                                         ep["score"].tolist()):
                ended[j] = (step, n, bool(af or off), sr)
    assert len(ended) == bank.S, "every episode must finish"
    assert any(failed for _, _, failed, _ in ended.values()), "this action must fail somewhere"
    for j, (step, n, failed, sr) in ended.items():
        assert n == step                       # length is the step the episode stopped on
        if failed:
            assert n < bank.T - 1              # it stopped early, before the log ran out
            assert sr == 0.0                   # and a failed scenario scores zero
        else:
            assert n == bank.T - 1             # otherwise it ran to the end of the log


# ----------------------------------------------------------------- 16 checkpoints
def test_checkpoint_round_trip_preserves_the_policy(bank, cfg, tmp_path):
    model = ActorCritic.for_cfg(cfg)
    X, Y, _, _ = build_dataset(bank, [0], cfg)
    before = model.act_mean(X[:32])
    path = str(tmp_path / "p.pt")
    model.save(path, sim_cfg=cfg, extra={"kind": "test", "train_tokens": ["a", "b"]})
    back, ck = ActorCritic.load(path)
    assert torch.allclose(before, back.act_mean(X[:32]))
    assert ck["extra"]["train_tokens"] == ["a", "b"]
    assert SimConfig.from_dict(ck["sim_cfg"]).to_dict() == cfg.to_dict()
    assert back.hparams == {"n_obs": 271, "n_act": 2, "hidden": 256, "layers": 3, "init_std": 0.2}
    assert Y.shape == (bank.T - 1, 2) and X.shape == (bank.T - 1, 271)
    assert float(Y.abs().max()) <= 1.0


def test_turning_into_crossing_traffic_is_at_fault(judge_bank, cfg):
    """A turning ego side-swiped by a moving crossing car failed to yield; the same contact going straight is not."""
    bank = judge_bank
    sc = torch.tensor([0])
    el, ew = float(bank.ego_size[0, 0]), float(bank.ego_size[0, 1])
    x, y, yaw = torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0])
    bank.agents[0, 0, 0] = torch.tensor([0.0, ew * 0.9, -1.57, 0.0, -8.0])    # at the ego's side, driving across
    bank.agents_valid[0, 0, 0] = True
    bank.agents_size[0, 0] = torch.tensor([el, ew])
    bank.agents_type[0, 0] = 0
    args = (bank, sc, x, y, yaw, torch.tensor([6.0]), torch.tensor([0.0]), torch.tensor([0]), cfg)
    coll, fault = collision_judge(*args, off_road=torch.tensor([False]), kappa=torch.tensor([0.0]))
    assert bool(coll[0]) and not bool(fault[0])
    coll, fault = collision_judge(*args, off_road=torch.tensor([False]), kappa=torch.tensor([-0.1]))
    assert bool(coll[0]) and bool(fault[0])
