"""Running whole episodes, and summarising them.

A policy is any callable ``policy(obs, env) -> normalised action``. Two are provided: one that
wraps a network and one that replays the expert's actions. ``run_episodes`` drives one episode per
scenario and returns one number per scenario per metric; ``summarize`` turns those into a mean and
a 95% bootstrap interval.
"""
import numpy as np
import torch

from .env import EPISODE_KEYS, VecEnv

BOOT_N = 10000
BOOT_SEED = 2026


def torch_policy(model):
    """The deterministic policy of a network: the mean action, clipped."""
    def fn(obs, env):
        return model.act_mean(obs)
    return fn


def expert_policy(obs, env):
    """Replay the expert's own actions, recovered from the log by inverting the motion model."""
    return env.expert_action()


def run_episodes(bank, policy, ids, cfg, reset_every=None, record=False, chunk=512):
    """One episode per scenario in ``ids``. Returns a dict of arrays, one entry per scenario."""
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    n = len(ids)
    out = {k: np.full(n, np.nan, np.float64) for k in EPISODE_KEYS}
    traj = np.zeros((n, bank.T + 1, 4), np.float32) if record else None

    for a in range(0, n, chunk):
        sub = ids[a:a + chunk]
        env = VecEnv(bank, cfg, num_envs=len(sub), scenario_ids=sub, auto_reset=False,
                     reset_every=reset_every)
        obs = env.reset(sub)
        last = 0
        if record:
            traj[a:a + len(sub), 0] = _state(env)
        for step in range(bank.T + 1):
            if not bool(env.alive.any()):
                break
            with torch.no_grad():
                u = policy(obs, env)
            obs, _, _, info = env.step(u)
            if record and step + 1 <= bank.T:
                traj[a:a + len(sub), step + 1] = _state(env)
                last = step + 1
            if "episode" in info:
                ep = info["episode"]
                j = ep["env_index"].cpu().numpy()
                for k in EPISODE_KEYS:
                    out[k][a + j] = ep[k].cpu().numpy()
        if record and last < bank.T:
            traj[a:a + len(sub), last + 1:] = traj[a:a + len(sub), last:last + 1]

    missing = np.isnan(out["at_fault"])
    if missing.any():
        raise RuntimeError(f"{int(missing.sum())} episodes never finished")
    if record:
        out["traj"] = traj
    return out


def _state(env):
    return torch.stack([env.x, env.y, env.yaw, env.v], -1).cpu().numpy()


def boot_ci(x, n=BOOT_N, seed=BOOT_SEED):
    """A 95% percentile bootstrap interval for the mean."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return float(x.mean()), float(x.mean())
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def summarize(res):
    """{metric: (mean, lo, hi)} for every per-scenario metric in a ``run_episodes`` result."""
    out = {}
    for k in EPISODE_KEYS:
        if k not in res:
            continue
        x = np.asarray(res[k], dtype=np.float64)
        lo, hi = boot_ci(x)
        out[k] = (float(x.mean()), lo, hi)
    return out
