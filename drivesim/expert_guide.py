"""Expert guide reward for RL (ours, user 2026-12-06; the idea of online_dmpc_to_learning's DMPC guide reward):
at every decision the SNU sampling planner (the CARLA expert) is asked what it would do in the env's current state,
and the policy gets W x exp(-((da / SIG_A)^2 + (dkappa / SIG_K)^2) / 2) for an action close to it (plantsim.PlantEnv
adds it in step()). SNU windows only (the planner's offline map is the campus). One planner per env slot in
forked worker processes (dagger_minisim.worker): build the guide BEFORE the bank loads.
"""
import multiprocessing as mp

import numpy as np
import torch

from dagger_minisim import worker

SIG_A, SIG_K = 0.25, 0.1             # normalised action units: 2 m/s^2, 0.046 1/m (train_rl --guide-sig-a)


class ExpertGuide:
    def __init__(self, workers=12):
        ctx = mp.get_context("fork")
        self.pipes = []
        for _ in range(workers):
            a, b = ctx.Pipe()
            ctx.Process(target=worker, args=(b,), daemon=True).start()
            self.pipes.append(a)
        self.W = workers
        self.bank = None

    def attach(self, bank):
        self.bank = bank
        dev = bank.route.device
        self.origin = torch.tensor([p.meta.get("origin", [0.0, 0.0])[:2] for p in bank.procs], dtype=torch.float32)
        self.snu = torch.tensor([p.meta.get("town") == "snu_eng_upper" for p in bank.procs], dtype=torch.bool)
        self.ready = None
        return self

    def reset(self, env, env_idx):
        """New episodes in env_idx: the planner of each slot gets the scenario's route (offline map frame)."""
        if self.ready is None or len(self.ready) != env.num_envs:
            self.ready = np.zeros(env.num_envs, bool)
        idx = env_idx.cpu().numpy() if torch.is_tensor(env_idx) else np.asarray(env_idx)
        sc = env.sc.cpu()
        per = [[] for _ in range(self.W)]
        for k in idx:
            s = int(sc[k])
            self.ready[k] = bool(self.snu[s])
            if not self.ready[k]:
                continue
            r = self.bank.route[s, :int(self.bank.route_len[s])].cpu().numpy() + self.origin[s].numpy()
            per[k % self.W].append((int(k), np.stack([r[:, 0], -r[:, 1]], 1)))
        for w, items in enumerate(per):
            self.pipes[w].send(("reset", items))
        for p in self.pipes:
            p.recv()

    def labels(self, env):
        """(N, 2) expert actions [a / 8, kappa / 0.46] (policy frame) and (N,) validity."""
        self.send(env)
        return self.recv(env)

    def send(self, env):
        """Ask every slot's planner about the env's current state; recv() collects (the GPU steps meanwhile)."""
        n = env.num_envs
        sc = env.sc.cpu().numpy()
        ag, ok = env.agent_state()
        ag, ok = ag.cpu().numpy(), ok.cpu().numpy()
        asz = self.bank.agents_size[env.sc].cpu().numpy()
        aty = self.bank.agents_type[env.sc].cpu().numpy()
        x, y, yaw, v = (t.cpu().numpy() for t in (env.x, env.y, env.yaw, env.v))
        tsim = env.t.cpu().numpy() * env.cfg.dt
        org = self.origin.numpy()[sc]
        per = [[] for _ in range(self.W)]
        for k in np.nonzero(self.ready[:n])[0]:
            j = np.nonzero(ok[k])[0]
            o = np.zeros((len(j), 9))
            o[:, 0] = j
            o[:, 1], o[:, 2] = ag[k, j, 0] + org[k, 0], -(ag[k, j, 1] + org[k, 1])
            o[:, 3], o[:, 4], o[:, 5] = -ag[k, j, 2], ag[k, j, 3], -ag[k, j, 4]
            o[:, 6], o[:, 7] = asz[k, j, 0], asz[k, j, 1]
            o[:, 8] = np.where(aty[k, j] == 1, 8, 0)
            per[k % self.W].append((int(k), (x[k] + org[k, 0], -(y[k] + org[k, 1]), -yaw[k], v[k]), o, float(tsim[k])))
        for w, items in enumerate(per):
            self.pipes[w].send(("plan", items))
        self._pending = (n, per)

    def recv(self, env):
        n, per = self._pending
        self._pending = None
        lab = np.zeros((n, 2), np.float32)
        for w, items in enumerate(per):
            for (k, *_), u in zip(items, self.pipes[w].recv()):
                lab[k] = u
        return torch.as_tensor(lab, device=env.device), torch.as_tensor(self.ready[:n].copy(), device=env.device)

    def reward(self, env, u, w):
        """(N,) guide reward for the policy's actions u (N, 2)."""
        lab, ok = self.labels(env)
        return self.score(lab, ok, u, w)

    @staticmethod
    def score(lab, ok, u, w):
        d = ((u[:, 0] - lab[:, 0]) / SIG_A) ** 2 + ((u[:, 1] - lab[:, 1]) / SIG_K) ** 2
        return w * torch.exp(-0.5 * d) * ok.float()


class GpuExpertGuide:
    """ExpertGuide with the batched GPU port of the planner (sampling_gpu.py; parity: test_sampling_gpu.py):
    same interface, no worker processes, the env's tensors are planned where they are."""

    def __init__(self, workers=0):
        self.bank, self.gp = None, None

    def attach(self, bank):
        self.bank = bank
        self.origin = torch.tensor([p.meta.get("origin", [0.0, 0.0])[:2] for p in bank.procs], dtype=torch.float64,
                                   device=bank.route.device)
        self.snu = torch.tensor([p.meta.get("town") == "snu_eng_upper" for p in bank.procs], dtype=torch.bool,
                                device=bank.route.device)
        return self

    def _planner(self, env):
        if self.gp is None:
            from sampling_gpu import BatchedSamplingPlanner
            from dagger_minisim import MAP_DIR
            from snu_taxi_sampling_planner.drivable import DrivableGrid
            self.gp = BatchedSamplingPlanner(DrivableGrid.from_map_dir(MAP_DIR), env.num_envs,
                                             self.bank.agents.shape[1], device=env.device)
            dummy = np.stack([np.arange(0.0, 50.0, 1.0), np.zeros(50)], 1)
            self.gp.reset(list(range(env.num_envs)), [dummy] * env.num_envs)
            self.ready = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        return self.gp

    def reset(self, env, env_idx):
        gp = self._planner(env)
        idx = env_idx.tolist() if torch.is_tensor(env_idx) else list(env_idx)
        sc = env.sc.cpu()
        routes = []
        for k in idx:
            s = int(sc[k])
            if bool(self.snu[s]):
                r = self.bank.route[s, :int(self.bank.route_len[s])].cpu().numpy() + self.origin[s].cpu().numpy()
                routes.append(np.stack([r[:, 0], -r[:, 1]], 1))
            else:                                               # not the campus: no expert (ready False)
                routes.append(np.stack([np.arange(0.0, 50.0, 1.0), np.zeros(50)], 1))
        gp.reset(idx, routes)
        self.ready[torch.as_tensor(idx, device=env.device)] = self.snu[env.sc[torch.as_tensor(idx, device=env.device)]]

    def send(self, env):
        gp = self._planner(env)
        ag, ok = env.agent_state()
        sc = env.sc
        org = self.origin[sc]
        M = ag.shape[1]
        obj = torch.zeros(env.num_envs, M, 9, dtype=torch.float64, device=env.device)
        obj[..., 0] = torch.arange(M, device=env.device)
        obj[..., 1], obj[..., 2] = ag[..., 0] + org[:, None, 0], -(ag[..., 1] + org[:, None, 1])
        obj[..., 3], obj[..., 4], obj[..., 5] = -ag[..., 2], ag[..., 3], -ag[..., 4]
        obj[..., 6], obj[..., 7] = self.bank.agents_size[sc][..., 0], self.bank.agents_size[sc][..., 1]
        obj[..., 8] = torch.where(self.bank.agents_type[sc] == 1, 8.0, 0.0)
        ego = torch.stack([env.x + org[:, 0], -(env.y + org[:, 1]), -env.yaw, env.v], 1).to(torch.float64)
        a, k, stop = gp.plan(ego, obj, ok & self.ready[:, None], env.t.to(torch.float64) * env.cfg.dt)
        lab = torch.stack([torch.where(stop, -1.0, (a / 8.0).clamp(-1, 1)),
                           torch.where(stop, 0.0, (-k / 0.46).clamp(-1, 1))], 1).float()
        self._pending = (lab, self.ready.clone())

    def recv(self, env):
        lab, ok = self._pending
        self._pending = None
        return lab, ok

    def labels(self, env):
        self.send(env)
        return self.recv(env)

    score = staticmethod(ExpertGuide.score)

    def reward(self, env, u, w):
        lab, ok = self.labels(env)
        return ExpertGuide.score(lab, ok, u, w)
