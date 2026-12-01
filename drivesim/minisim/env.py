"""The step: a vectorised closed-loop environment over a bank of scenarios.

One ``VecEnv`` drives the ego in ``num_envs`` scenarios at once. Every other agent replays its log,
which is nuPlan's non-reactive setting. Nothing here loops over environments.

The motion model uses the state at the box centre:

    v' = clip(v + a dt, 0, v_max),   d = (v + v') dt / 2,   psi' = psi + kappa d
    x' = x + d cos(psi + kappa d / 2),   y' = y + d sin(psi + kappa d / 2)

An episode ends at the first at-fault collision, the first off-road, or the end of the log.
"""
import numpy as np
import torch

from .geometry import project_to_route
from .judges import collision_judge, offroad_judge, progress_step
from .obs import build_obs

EPISODE_KEYS = ("at_fault", "offroad", "collision", "score", "progress_ratio", "ade",
                "max_abs_lat", "return", "length")


class VecEnv:
    def __init__(self, bank, cfg, num_envs=None, scenario_ids=None, auto_reset=True,
                 reset_every=None, seed=0):
        self.bank, self.cfg = bank, cfg
        self.device = bank.route.device
        self.pool = (torch.arange(bank.S, device=self.device) if scenario_ids is None
                     else torch.as_tensor(scenario_ids, dtype=torch.long,
                                          device=self.device))
        self.num_envs = int(num_envs) if num_envs else int(self.pool.numel())
        self.auto_reset = auto_reset
        self.reset_every = reset_every if (reset_every or 0) > 0 else None
        self.T = bank.T
        self.gen = torch.Generator().manual_seed(seed)
        self.ep_count = 0
        n = self.num_envs
        f = lambda: torch.zeros(n, device=self.device)
        self.sc = torch.zeros(n, dtype=torch.long, device=self.device)
        self.t = torch.zeros(n, dtype=torch.long, device=self.device)
        self.alive = torch.ones(n, dtype=torch.bool, device=self.device)
        self.x, self.y, self.yaw, self.v = f(), f(), f(), f()
        self.s, self.lat, self.s0 = f(), f(), f()
        self.prev_u = torch.zeros(n, 2, device=self.device)
        self.acc = {k: f() for k in ("progress", "ade_sum", "ade_n", "max_abs_lat", "return")}
        self.flag = {k: torch.zeros(n, dtype=torch.bool, device=self.device)
                     for k in ("at_fault", "offroad", "collision")}
        self.reset()

    # ------------------------------------------------------------------ reset
    def _sample(self, k):
        j = torch.randint(int(self.pool.numel()), (k,), generator=self.gen)
        return self.pool[j.to(self.device)]

    def reset(self, ids=None):
        """Place a scenario in every environment and return the first observation.

        ``ids`` gives the scenario index for each environment; without it the scenarios are taken
        in order (evaluation) or sampled from the pool (training).
        """
        if ids is None:
            if self.auto_reset:
                ids = self._sample(self.num_envs)
            else:
                if int(self.pool.numel()) != self.num_envs:
                    raise ValueError("auto_reset=False needs one scenario per environment")
                ids = self.pool
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        self._place(torch.arange(self.num_envs, device=self.device), ids)
        return self.observe()

    def _place(self, env_idx, sc):
        b = self.bank
        self.sc[env_idx] = sc
        self.t[env_idx] = 0
        self.x[env_idx] = b.ego_log[sc, 0, 0]
        self.y[env_idx] = b.ego_log[sc, 0, 1]
        self.yaw[env_idx] = b.ego_log[sc, 0, 2]
        self.v[env_idx] = b.ego_log[sc, 0, 3]
        self.s[env_idx] = b.ego_s[sc, 0]
        self.s0[env_idx] = b.ego_s[sc, 0]
        self.lat[env_idx] = b.ego_lat[sc, 0]
        self.prev_u[env_idx] = 0.0
        self.alive[env_idx] = True
        for v in self.acc.values():
            v[env_idx] = 0.0
        for v in self.flag.values():
            v[env_idx] = False

    def agent_state(self):
        """Other agents at the current step: (states (N, A, 5), valid (N, A)). The log here; reactive envs
        override it."""
        from .judges import logged_agents
        return logged_agents(self.bank, self.sc, self.t)

    # ------------------------------------------------------------------ observation
    def observe(self):
        return build_obs(self.bank, self.sc, self.x, self.y, self.yaw, self.v,
                         self.s, self.lat, self.t, self.cfg)

    def expert_action(self):
        """The normalised expert action for each environment's current step."""
        a = self.bank.expert_act[self.sc, self.t.clamp(0, self.T - 1)]
        sc_ = torch.tensor([self.cfg.action.accel_scale, self.cfg.action.curv_scale],
                           device=self.device)
        return (a / sc_).clamp(-1.0, 1.0)

    # ------------------------------------------------------------------ step
    def step(self, u):
        """Advance every live environment by one step. ``u`` is the normalised action, (N, 2)."""
        b, cfg, rc = self.bank, self.cfg, self.cfg.reward
        u = torch.as_tensor(u, dtype=torch.float32, device=self.device)
        u = torch.stack([u[:, 0].clamp(getattr(self, "u_a_min", -1.0), 1.0), u[:, 1].clamp(-1.0, 1.0)], 1)
        a = u[:, 0] * cfg.action.accel_scale
        k = u[:, 1] * cfg.action.curv_scale
        live = self.alive
        dt = cfg.dt

        v2 = (self.v + a * dt).clamp(0.0, cfg.action.v_max)
        d = 0.5 * (self.v + v2) * dt
        mid = self.yaw + 0.5 * k * d
        nx = self.x + d * torch.cos(mid)
        ny = self.y + d * torch.sin(mid)
        nyaw = self.yaw + k * d
        self.x = torch.where(live, nx, self.x)
        self.y = torch.where(live, ny, self.y)
        self.yaw = torch.where(live, nyaw, self.yaw)
        self.v = torch.where(live, v2, self.v)
        self.t = torch.where(live, self.t + 1, self.t)

        s_prev = self.s
        s_new, lat_new, _ = project_to_route(b.route, b.route_len, self.sc,
                                             self.x, self.y, b.route_ds, s_hint=self.s)
        self.s = torch.where(live, s_new, self.s)
        self.lat = torch.where(live, lat_new, self.lat)

        # ---- judges
        el, ew = b.ego_size[self.sc, 0], b.ego_size[self.sc, 1]
        off_now = offroad_judge(b, self.sc, self.x, self.y, self.yaw, el, ew)
        coll, fault = collision_judge(b, self.sc, self.x, self.y, self.yaw, self.v, self.lat,
                                      self.t, cfg, off_road=off_now, agents=self.agent_state(), kappa=k)
        off, coll, fault = off_now & live, coll & live, fault & live

        # ---- reward
        ds = progress_step(s_prev, self.s, b.expert_s_end[self.sc])
        over = (self.lat.abs() - rc.lateral_free).clamp(min=0.0)
        jerk = ((u - self.prev_u) ** 2).sum(1)
        r = (rc.progress * ds
             + rc.collision * fault.to(torch.float32)
             + rc.offroad * off.to(torch.float32)
             + rc.lateral * over * dt
             + rc.comfort * jerk)
        r = torch.where(live, r, torch.zeros_like(r))
        self.prev_u = torch.where(live[:, None], u, self.prev_u)

        # ---- accumulate
        lx = b.ego_log[self.sc, self.t.clamp(0, self.T - 1), 0]
        ly = b.ego_log[self.sc, self.t.clamp(0, self.T - 1), 1]
        err = torch.sqrt((self.x - lx) ** 2 + (self.y - ly) ** 2)
        lf = live.to(torch.float32)
        self.acc["progress"] += ds * lf
        self.acc["ade_sum"] += err * lf
        self.acc["ade_n"] += lf
        self.acc["max_abs_lat"] = torch.maximum(self.acc["max_abs_lat"], self.lat.abs() * lf)
        self.acc["return"] += r
        self.flag["offroad"] |= off
        self.flag["collision"] |= coll
        self.flag["at_fault"] |= fault

        # ---- termination
        term = torch.zeros_like(live)
        if rc.terminate_on_collision:
            term |= fault
        if rc.terminate_on_offroad:
            term |= off
        timeout = self.t >= (self.T - 1)
        done = (term | timeout) & live

        info = {}
        if bool(done.any()):
            idx = done.nonzero(as_tuple=True)[0]
            info["episode"] = self._episode(idx)
            self.ep_count += int(idx.numel())
            self.alive = self.alive & ~done
            if self.auto_reset:
                self._place(idx, self._sample(int(idx.numel())))

        # a snap back to the log, for the reset-every-k experiment
        if self.reset_every is not None:
            self._snap(live & ~done)

        return self.observe(), r, done, info

    def _snap(self, mask):
        hit = mask & (self.t % self.reset_every == 0)
        if not bool(hit.any()):
            return
        idx = hit.nonzero(as_tuple=True)[0]
        b, sc, t = self.bank, self.sc[hit], self.t[hit].clamp(0, self.T - 1)
        self.x[idx] = b.ego_log[sc, t, 0]
        self.y[idx] = b.ego_log[sc, t, 1]
        self.yaw[idx] = b.ego_log[sc, t, 2]
        self.v[idx] = b.ego_log[sc, t, 3]
        self.s[idx] = b.ego_s[sc, t]
        self.lat[idx] = b.ego_lat[sc, t]

    def _episode(self, idx):
        b = self.bank
        denom = (b.expert_s_end[self.sc[idx]] - self.s0[idx]).clamp(min=1e-3)
        ratio = (self.acc["progress"][idx] / denom).clamp(0.0, 1.0)
        at_fault = self.flag["at_fault"][idx]
        off = self.flag["offroad"][idx]
        clean = (~at_fault) & (~off)
        ep = {
            "env_index": idx,
            "scenario": self.sc[idx].clone(),
            "at_fault": at_fault.to(torch.float32),
            "offroad": off.to(torch.float32),
            "collision": self.flag["collision"][idx].to(torch.float32),
            "progress_ratio": ratio,
            "score": clean.to(torch.float32) * ratio,
            "ade": self.acc["ade_sum"][idx] / self.acc["ade_n"][idx].clamp(min=1.0),
            "max_abs_lat": self.acc["max_abs_lat"][idx],
            "return": self.acc["return"][idx],
            "length": self.t[idx].to(torch.float32),
        }
        return ep
