#!/usr/bin/env python3
"""Teacher RL: PolicyFlow PPO from the BC policy in minisim (5 Hz, safety projection in the loop).

    python train_rl.py --data ../datasets/sim_v1 --init ../runs/sim_bc_v1/last.pt --out ../runs/sim_rl_v1 \
        --device cuda --envs 1024 --rollouts 32 --iters 2000

KL to the frozen BC policy with a floor (--kl-min) keeps it near the expert's behaviour. Logs one json line per
iteration (episode score, at-fault, off-road, goal, projection interventions, PolicyFlow losses) to <out>/log.jsonl;
closed-loop evaluation on the validation routes every --eval-every iterations; checkpoints {"actor", "critic"}.
"""
import argparse
import copy
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "policyflow"))
import plantsim as P  # noqa: E402  (after the path: our PolicyFlow copy has the KL-skip / EWMA deadlock fix)
from minisim import SimConfig
from minisim.data import load_subset, scenario_files
from policyflow_torch.agents import PolicyFlow  # noqa: E402
from policyflow_torch.storage import ReplayBuffer

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--init", required=True, help="plantsim checkpoint to start the actor from (BC or an earlier RL run)")
ap.add_argument("--ref", default="", help="BC checkpoint for the reference KL (default: --init)")
ap.add_argument("--resume", action="store_true", help="--init is an RL checkpoint of this run (e.g. after a crash): "
                "also load its critic (and optimizer if saved), continue the iteration count and the KL schedule, no "
                "actor freeze / warm-up; log.jsonl is appended. Pass --ref <run>/bc/last.pt")
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--guide", type=float, default=0.0, help="expert guide reward per decision at the start (0 = off)")
ap.add_argument("--guide-min", type=float, default=0.01, help="guide weight floor after --guide-decay iterations")
ap.add_argument("--guide-decay", type=int, default=500, help="iterations of the linear guide decay")
ap.add_argument("--guide-workers", type=int, default=14, help="sampling-planner processes for the guide")
ap.add_argument("--guide-gpu", action="store_true", help="the batched GPU port of the planner (sampling_gpu.py)")
ap.add_argument("--eval-range-only", action="store_true", help="drop hard scenes beyond the eval set (plantsim.within_eval)")
ap.add_argument("--guide-sig-a", type=float, default=0.0, help="expert_guide.SIG_A (0: keep 0.25)")
ap.add_argument("--collision-scale", type=float, default=1.0, help="plantsim.COLL_MULT")
ap.add_argument("--drop-tokens", default="", help="JSON list of tokens kept out of the RL training pool (e.g. hard scenes the expert fails)")
ap.add_argument("--critic-init", default="", help="RL checkpoint whose critic starts this run (with --init = the same checkpoint)")
ap.add_argument("--brake-cand", type=float, default=0.0, help="plantsim.BRAKE_CAND (0: keep); stop-and-stay leads (12-07, D3)")
ap.add_argument("--brake-stay", type=float, default=0.0, help="plantsim.BRAKE_STAY (0: keep)")
ap.add_argument("--brake-crawl", type=float, default=-1.0, help="plantsim.BRAKE_CRAWL (-1: keep)")
ap.add_argument("--task-bonus", type=float, default=1.0, help="scale of the task-success bonus (plantsim.W_TASK, W_TASK_TOP); 0 = the v10d reward")
ap.add_argument("--guide-every", type=int, default=2, help="guide reward every N decisions (x N, same expected sum)")
ap.add_argument("--window-stride", type=int, default=0, help="keep windows starting every N source frames (40 = 10 s); 0 = all")
# PPO settings follow the grasp / insertion runs (XHandHolidayPolicyFlowCfg in isaaclab3_newton
# scripts/reinforcement_learning/policyflow/xhand_holiday_models.py + its CLI defaults): no KL-adaptive LR,
# PPO-EWMA, actor 5e-5, critic 1e-3, 16 minibatches, 1 epoch, BC-reference KL 0.1 decaying over 100 updates.
# The PlanT encoder (BERT + token embeddings) is frozen in RL by default, so only the condition projection and the
# flow head (~0.9 M parameters, an MLP like the grasp actor) learn: the 26 M-parameter encoder made PPO diverge at
# grasp learning rates (KL 83 at 5e-5) and needed 17 GB.
# Start: BC checkpoint; actor frozen for --actor-freeze updates while the fresh critic fits, then the actor LR ramps
# up over --warmup updates. Differences from grasp: gamma 0.99 (0.998 diverged the critic: every clean episode ends
# in a window truncation bootstrapped with V), critic on fixed-scaled observations (plantsim.Critic), BC-reference
# KL keeps a floor (design doc), no tanh squash (BC was trained on unsquashed targets).
ap.add_argument("--envs", type=int, default=512)
ap.add_argument("--rollouts", type=int, default=32, help="decisions per env per iteration (6.4 s)")
ap.add_argument("--iters", type=int, default=900)
ap.add_argument("--mini-batches", type=int, default=16)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--gamma", type=float, default=0.99)
ap.add_argument("--lr", type=float, default=2e-5, help="actor; 5e-5 KL-skipped whole updates by ~iter 90 (round 3)")
ap.add_argument("--critic-lr", type=float, default=3e-4)
ap.add_argument("--actor-freeze", type=int, default=30, help="PPO updates with actor LR 0 (critic fits first)")
ap.add_argument("--warmup", type=int, default=10, help="PPO updates of linear actor LR ramp after the freeze")
ap.add_argument("--train-encoder", action="store_true", help="also fine-tune the PlanT encoder in RL")
ap.add_argument("--reactive-frac", type=float, default=0.5, help="training envs with IDM agents (DriveRL 1:1)")
ap.add_argument("--rest-frac", type=float, default=0.2, help="reactive training envs started from rest at the logged pose")
ap.add_argument("--no-randomize", action="store_true", help="logged start step, no front-vehicle braking")
ap.add_argument("--std", type=float, default=0.2, help="initial exploration std in normalised action units")
ap.add_argument("--kl0", type=float, default=0.1)
ap.add_argument("--kl-decay", type=float, default=100.0)
ap.add_argument("--kl-min", type=float, default=0.01)
ap.add_argument("--kl-skip", type=float, default=0.0, help="skip minibatches whose approx KL exceeds this (0: off; dual-clip instead)")
ap.add_argument("--dual-clip", type=float, default=3.0, help="dual-clip PPO bound for A < 0 (0: off)")
ap.add_argument("--no-project", action="store_true")
ap.add_argument("--no-chain", action="store_true", help="ideal (a, kappa) instead of the measured deploy control chain (plantsim.CHAIN)")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--snu-buses", type=float, default=2 / 3, help="share of the still vehicles in SNU windows made bus-sized (deploy scene, plantsim.snu_buses); 0: off")
ap.add_argument("--snu-limit-kmh", type=float, default=0.0, help="RL pool: SNU windows with this speed limit only (deploy runs rl_speed_limit_kmh 30); 0: all")
ap.add_argument("--sources", default="plant", choices=("plant", "plant_snu", "all", "snu"), help="plant: PlanT 2.0 HF data only; plant_snu: + our SNU map windows")
ap.add_argument("--eval-every", type=int, default=50)
ap.add_argument("--intrude-curriculum", type=int, default=0, help="iterations over which the largest '+onc' / '+bus' "
                "intrusion p allowed in the training pool rises from 0.5 to 2.0 m (make_hard_scenes; 0: all from the start)")
ap.add_argument("--pass-weight", type=int, default=1, help="'+bus' / '+busgo' windows (a bus to overtake) appear this many "
                "times in the training pool")
ap.add_argument("--eval-num", type=int, default=0, help="first N moving validation windows (0: all)")
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
torch.manual_seed(0)

cfg = SimConfig()
guide = None
P.W_TASK, P.W_TASK_TOP = P.W_TASK * A.task_bonus, P.W_TASK_TOP * A.task_bonus   # step() reads the module globals
P.COLL_MULT = A.collision_scale
P.BRAKE_CAND = A.brake_cand or P.BRAKE_CAND
P.BRAKE_STAY = A.brake_stay or P.BRAKE_STAY
P.BRAKE_CRAWL = P.BRAKE_CRAWL if A.brake_crawl < 0 else A.brake_crawl
if A.guide > 0:                                     # fork the planner workers before the bank loads (RAM)
    from expert_guide import ExpertGuide, GpuExpertGuide
    guide = GpuExpertGuide() if A.guide_gpu else ExpertGuide(A.guide_workers)
    if A.guide_sig_a:
        import expert_guide
        expert_guide.SIG_A = A.guide_sig_a
tokens = P.select_tokens(A.data, A.sources, A.limit)
if A.eval_range_only:                              # hard scenes beyond the eval set out (train and val)
    n0 = len(tokens)
    tokens = [t for t in tokens if P.within_eval(t)]
    print(f"eval-range hard scenes only: {n0} -> {len(tokens)} windows", flush=True)
if A.window_stride:                  # 12-05: sim_v12h windows start every 5 s; RL starts anywhere in the
    tokens = [t for t in tokens if P.window_start(t) % A.window_stride == 0]   # first 7 s, so 10 s is enough (VRAM)
bank = load_subset(A.data, tokens, cfg, device=A.device)
P.use_ego_size(bank)                               # SNU robotaxi body (4WS, see plantsim.EGO_SIZE)
if A.snu_buses > 0:
    print(f"SNU still vehicles made buses: {P.snu_buses(bank, A.snu_buses)}")
tr, va = P.route_split(bank.tokens)
va = va or tr[-max(1, len(tr) // 20):]
if A.snu_limit_kmh > 0:                            # deploy speed limit for the SNU windows
    lim_ok = lambda i: not P.is_snu(bank.tokens[i]) or abs(float(bank.speed_limit[i]) * 3.6 - A.snu_limit_kmh) < 0.5  # noqa: E731
    tr, va = [i for i in tr if lim_ok(i)], [i for i in va if lim_ok(i)]
tr = P.moving_ids(bank, tr, keep_still=0.25)       # most stuck / queue windows out of the pool
if A.drop_tokens:                                  # e.g. hard scenes the expert itself fails (eval_by_cat --split train)
    import json as _json
    drop = set(_json.load(open(A.drop_tokens)))
    n0 = len(tr)
    tr = [i for i in tr if bank.tokens[i] not in drop]
    print(f"--drop-tokens: training pool {n0} -> {len(tr)}", flush=True)
va = P.moving_ids(bank, va)                         # evaluation: windows where the expert actually drives
va_snu = [i for i in va if P.is_snu(bank.tokens[i])]  # SNU windows: own eval, so "eval" stays comparable
va = [i for i in va if not P.is_snu(bank.tokens[i])]
env = P.PlantEnv(bank, cfg, num_envs=A.envs, project=not A.no_project, randomize=not A.no_randomize,
                 reactive_frac=A.reactive_frac, rest_frac=A.rest_frac, chain=not A.no_chain)
if guide is not None:
    env.guide, env.w_guide, env.guide_every = guide.attach(bank), A.guide, A.guide_every
tr = [i for i in tr for _ in range(A.pass_weight if "+bus" in bank.tokens[i] else 1)]   # overtaking share up
env.pool = torch.tensor(tr, device=env.device)
import re  # noqa: E402
tr_p = torch.tensor([float(m.group(1)) if (m := re.search(r"\+(?:onc|busgo|bus)([0-9.]+)", bank.tokens[i])) else 0.0
                     for i in tr], device=env.device)          # intrusion of the oncoming car / bus (0 for the rest)
pool_all, p_max = env.pool, None
print(f"{bank}  train {len(tr)}  val {len(va)}  val SNU {len(va_snu)}  envs {A.envs}")

actor = P.make_actor(A.device, A.init, std_init=A.std)
P.no_dropout(actor.model)                           # before the BC reference copy below
if not A.train_encoder:                             # RL trains the condition projection + flow head only
    for p_ in actor.model["condition"].parameters():
        p_.requires_grad_(False)
    for p_ in actor.model["condition"].proj.parameters():
        p_.requires_grad_(True)
n_train = sum(p_.numel() for p_ in actor.model.parameters() if p_.requires_grad)
print(f"actor parameters trained in RL: {n_train / 1e6:.2f} M")
critic = P.make_critic(A.device, actor)            # frozen copy of the actor's BC-trained BEV encoder
actor.init_proximal(beta_prox=0.941)                # PPO-EWMA proximal policy
rb = ReplayBuffer(memory_size=A.rollouts, num_envs=A.envs, device=A.device)
agent = PolicyFlow(models={"actor": actor, "critic": critic}, replay_buffer=rb, device=A.device, cfg={
    "learning_rate": A.lr, "critic_learning_rate": A.critic_lr, "mini_batches": A.mini_batches,
    "learning_epochs": A.epochs, "discount_factor": A.gamma, "lam": 0.95, "time_limit_bootstrap": True,
    "ratio_clip": 0.2, "clip_predicted_values": True, "value_clip": 0.2, "value_loss_scale": 1e-4,
    "gaussian_entropy_loss_scale": 1e-5, "brownian_reg_loss_scale": 1e-4, "grad_norm_clip": 1.0,
    "use_kl_lr_schedule": False, "use_ewma": True, "beta_prox": 0.941,
    "actor_lr_warmup_steps": 0,             # freeze + ramp done below (PolicyFlow's warm-up has no freeze)
    "action_clip": 0.0,                      # no tanh squash: the env clips to [-1, 1] (BC targets reach +-1)
    "bc_ref_kl_coef0": A.kl0, "bc_ref_kl_decay_steps": A.kl_decay, "bc_ref_kl_min": A.kl_min,
    "kl_skip_threshold": A.kl_skip, "dual_clip": A.dual_clip})
agent.init_replay_buffer(P.CRITIC_OBS_DIM, P.OBS_DIM, P.act_dim(actor))
if A.ref and A.ref != A.init:                       # e.g. continuing from RL: the KL anchor stays the BC policy
    ref = P.make_actor(A.device, A.ref, std_init=A.std)
    P.no_dropout(ref.model)
    with torch.no_grad():                           # same exploration std as the actor: KL compares the means
        ref.model["variance"]._log_std.copy_(actor.model["variance"]._log_std)
    agent.set_bc_ref_model(ref)
else:
    agent.set_bc_ref_model(copy.deepcopy(actor))

start = 1
if A.critic_init:                                   # continue from an RL checkpoint as a new run (12-07): its critic,
    critic.load_state_dict(torch.load(A.critic_init, map_location=A.device)["critic"])   # fresh optimizer / iter count
    print(f"critic from {A.critic_init}", flush=True)
if A.resume:
    ck0 = torch.load(A.init, map_location=A.device)
    critic.load_state_dict(ck0["critic"])
    if "optimizer" in ck0:
        agent.optimizer.load_state_dict(ck0["optimizer"])
    agent._bc_ref_update_step = agent._actor_lr_update_step = ck0["iter"]   # one PPO update per iteration
    start, A.actor_freeze, A.warmup = ck0["iter"] + 1, 0, 1
    print(f"resumed at iteration {start} (critic{' + optimizer' if 'optimizer' in ck0 else ''} loaded)")
obs, info = env.reset()
logf = open(os.path.join(A.out, "log.jsonl"), "a")
t0 = time.time()
for it in range(start, A.iters + 1):
    eps = {}
    for _ in range(A.rollouts):
        with torch.inference_mode():
            u, ainfo = agent.draw_actions(obs, info)
            nobs, r, term, info = env.step(u)
            # PolicyFlow wants dones = terminated | truncated (isaaclab_wrapper.py:54): it bootstraps the time-out
            # with gamma*V itself, and GAE must not run on into the next episode's values (it did: V grew ~10x per
            # 50 iterations and blew up the critic in every earlier run)
            agent.process_transition(observations_dict=obs, environement_info=info, actions=u, rewards=r.clone(),
                                     next_observations_dict=nobs, dones=term | (info["time_outs"] > 0), actions_info=ainfo)
        obs = nobs
        for k, v in info.get("episodes", {}).items():
            if k not in ("env_index", "scenario"):
                eps.setdefault(k, []).append(v.float().cpu())
    if A.intrude_curriculum:                          # easy -> hard: more intrusion only as training goes on
        pm = round(min(2.0, 0.5 + 1.5 * (it - 1) / A.intrude_curriculum) * 2) / 2   # 0.5 m steps
        if pm != p_max:
            p_max, env.pool = pm, pool_all[tr_p <= pm + 1e-6]
            print(f"iteration {it}: pool intrusion <= {pm} m ({len(env.pool)} windows)", flush=True)
    if guide is not None:                             # guide: A.guide -> A.guide_min over A.guide_decay iterations
        env.w_guide = max(A.guide_min, A.guide * (1.0 - (it - 1) / max(1, A.guide_decay)))
    lr_now = 0.0 if it <= A.actor_freeze else A.lr * min(1.0, (it - A.actor_freeze) / max(1, A.warmup))
    agent.optimizer.param_groups[0]["lr"] = lr_now   # group 0 = actor
    try:
        stats = agent.update()
    except AttributeError:          # PolicyFlow: every minibatch KL-skipped -> its stats are left as floats
        stats = {"Loss/all_minibatches_skipped": 1.0}
    rec = {"iter": it, "min": round((time.time() - t0) / 60, 1), **({"pool_intrude_max": p_max} if p_max is not None else {}),
           **{f"ep/{k}": float(torch.cat(v).mean()) for k, v in eps.items()},
           **{k: (float(v) if torch.is_tensor(v) or isinstance(v, (int, float)) else v) for k, v in stats.items()}}
    if it % A.eval_every == 0 or it == A.iters:
        ev = va[:A.eval_num] if A.eval_num > 0 else va
        if ev:                                        # none with --sources snu
            rec["eval"] = P.evaluate(actor, bank, cfg, ev, project=not A.no_project, chain=not A.no_chain)
            rec["eval_reactive"] = P.evaluate(actor, bank, cfg, ev, project=not A.no_project, reactive=True, chain=not A.no_chain)
        if va_snu:
            rec["eval_snu"] = P.evaluate(actor, bank, cfg, va_snu, project=not A.no_project, chain=not A.no_chain)
            rec["eval_snu_reactive"] = P.evaluate(actor, bank, cfg, va_snu, project=not A.no_project, reactive=True, chain=not A.no_chain)
        ck = {"actor": actor.model.state_dict(), "critic": critic.state_dict(), "optimizer": agent.optimizer.state_dict(),
              "iter": it, "args": vars(A)}
        torch.save(ck, os.path.join(A.out, f"rl_{it:05d}.pt"))
        torch.save(ck, os.path.join(A.out, "last.pt"))
    logf.write(json.dumps(rec) + "\n")
    logf.flush()
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
