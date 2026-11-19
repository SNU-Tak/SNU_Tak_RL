"""Loading scenarios into a bank of tensors.

A :class:`ScenarioBank` holds many scenarios as stacked tensors so that the environment can step
all of them with no Python loop over scenarios. Per-scenario objects stay available as
``bank.procs[i]`` for drawing and for the validator.
"""
import glob
import json
import os
import random

import numpy as np
import torch

from .scenario import ROUTE_DS, ScenarioProc, load_scenario


def scenario_files(data_dir):
    """token -> path for every scenario file in a directory."""
    out = {}
    for p in sorted(glob.glob(os.path.join(data_dir, "*.npz"))):
        out[os.path.splitext(os.path.basename(p))[0]] = p
    return out


def read_split(path):
    with open(path) as f:
        return json.load(f)


def write_split(path, split):
    with open(path, "w") as f:
        json.dump(split, f, indent=1)


def dataset_seed(split=None, data_dir=None):
    """The seed of the dataset in use, or ``None`` if nothing recorded it.

    ``make_synth.py`` writes it to ``<data>/dataset.json`` and ``make_split.py`` copies it into
    ``split.json``; either is enough. Every team generates its own scenarios, so a table of results
    means little without the seed that produced them -- the scripts print it with their numbers.
    """
    if isinstance(split, dict):
        s = (split.get("meta") or {}).get("data_seed")
        if s is not None:
            return int(s)
    if data_dir:
        path = os.path.join(data_dir, "dataset.json")
        if os.path.exists(path):
            with open(path) as f:
                s = json.load(f).get("data_seed")
            if s is not None:
                return int(s)
    return None


def subset_from(tokens, n, seed=0):
    """A deterministic subset of ``n`` tokens.

    Used for ``--num-train 50``: the same 50 scenarios every time, so that "the 50 it trained on"
    and "the 50 we evaluate" are the same set. ``n < 0`` means all of them.
    """
    toks = sorted(tokens)
    if n is None or n < 0 or n >= len(toks):
        return toks
    rng = random.Random(seed)
    return sorted(rng.sample(toks, n))


class ScenarioBank:
    """Stacked scenarios. Attribute shapes use S scenarios, A agents, T steps."""

    def __init__(self, procs, cfg, device="cpu"):
        self.procs = procs
        self.cfg = cfg
        self.device = device
        self.S = len(procs)
        self.T = int(min(p.T for p in procs))
        A = max(p.agents.shape[0] for p in procs)
        R = max(p.R for p in procs)
        T = self.T

        self.meta = [{"token": p.token, "scenario_type": p.scenario_type} for p in procs]
        self.tokens = [p.token for p in procs]

        def z(*shape, dtype=torch.float32):
            return torch.zeros(*shape, dtype=dtype)

        self.ego_log = z(self.S, T, 4)
        self.ego_size = z(self.S, 2)
        self.ego_s = z(self.S, T)
        self.ego_lat = z(self.S, T)
        self.expert_act = z(self.S, T, 2)
        self.expert_s_end = z(self.S)
        self.agents = z(self.S, A, T, 5)
        self.agents_valid = z(self.S, A, T, dtype=torch.bool)
        self.agents_size = z(self.S, A, 2)
        self.agents_type = z(self.S, A, dtype=torch.long)
        self.route = z(self.S, R, 2)
        self.route_yaw = z(self.S, R)
        self.route_curv = z(self.S, R)
        self.route_len = z(self.S, dtype=torch.long)
        # CARLA exports: the speed limit the expert obeyed [m/s] (synthetic scenarios: none -> 50 km/h)
        self.speed_limit = torch.tensor([float(p.meta.get("speed_limit", 50 / 3.6)) for p in procs])

        # one drivable mask per distinct road, shared by every scenario that uses it
        roads, idx = {}, []
        for p in procs:
            key = p.meta.get("road_key", p.token)
            if key not in roads:
                roads[key] = (len(roads), p.drivable, p.drivable_tol, p.solid, p.bev)
            idx.append(roads[key][0])
        # packed back to back, one uint8 per pixel (bit 0 drivable, bit 1 with tolerance, bit 2 solid lane marking,
        # bits 3-5 PlanT's BEV class): CARLA crops vary 180..670 px a side, and padding all to the largest cost
        # 16.6 GB for 18k scenarios instead of ~2
        order = sorted(roads.values(), key=lambda r: r[0])
        self.raster_hw = torch.tensor([r[1].shape for r in order], dtype=torch.long)
        sizes = self.raster_hw.prod(1)
        self.raster_off = torch.cat([torch.zeros(1, dtype=torch.long), sizes.cumsum(0)[:-1]])
        self.raster = torch.cat([torch.from_numpy(d_.astype(np.uint8) | (t_.astype(np.uint8) << 1)
                                                  | (l_.astype(np.uint8) << 2) | (c_ << 3)).flatten()
                                 for _, d_, t_, l_, c_ in order])
        self.raster_idx = torch.tensor(idx, dtype=torch.long)
        self.raster_origin = z(self.S, 2)
        self.raster_res = z(self.S)

        for i, p in enumerate(procs):
            self.ego_log[i] = torch.from_numpy(p.ego_kin[:T])
            self.ego_size[i] = torch.from_numpy(p.ego_size)
            self.ego_s[i] = torch.from_numpy(p.ego_s[:T])
            self.ego_lat[i] = torch.from_numpy(p.ego_lat[:T])
            self.expert_act[i] = torch.from_numpy(p.expert_act[:T])
            self.expert_s_end[i] = p.s_end
            a = p.agents.shape[0]
            if a:
                self.agents[i, :a] = torch.from_numpy(p.agents[:, :T])
                self.agents_valid[i, :a] = torch.from_numpy(p.agents_valid[:, :T])
                self.agents_size[i, :a] = torch.from_numpy(p.agents_size)
                self.agents_type[i, :a] = torch.from_numpy(p.agents_type)
            self.route[i, :p.R] = torch.from_numpy(p.route)
            self.route_yaw[i, :p.R] = torch.from_numpy(p.route_yaw)
            self.route_curv[i, :p.R] = torch.from_numpy(p.route_curv)
            self.route_len[i] = p.R
            self.raster_origin[i] = torch.tensor(p.raster_origin)
            self.raster_res[i] = p.raster_res

        self.route_ds = ROUTE_DS
        self.to(device)

    def to(self, device):
        for k, v in list(self.__dict__.items()):
            if isinstance(v, torch.Tensor):
                setattr(self, k, v.to(device))
        self.device = device
        return self

    def index(self, token):
        return self.tokens.index(token)

    def __repr__(self):
        return f"ScenarioBank(S={self.S}, T={self.T}, roads={self.raster_hw.shape[0]})"


def load_subset(data_dir, tokens, cfg, device="cpu", verbose=True):
    """Load ``tokens`` (or every scenario when ``tokens`` is None) into a :class:`ScenarioBank`."""
    files = scenario_files(data_dir)
    if tokens is None:
        tokens = sorted(files)
    missing = [t for t in tokens if t not in files]
    if missing:
        raise FileNotFoundError(f"{len(missing)} scenarios not in {data_dir}, e.g. {missing[:3]}")
    roads, procs = {}, []
    for n, t in enumerate(tokens):
        procs.append(ScenarioProc(load_scenario(files[t]), cfg, roads))
        if verbose and (n + 1) % 200 == 0:
            print(f"  loaded {n + 1}/{len(tokens)}")
    bank = ScenarioBank(procs, cfg, device)
    if verbose:
        print(f"  {bank}")
    return bank


def build_dataset_tokens(split, subset, num=None, seed=0):
    """Resolve ``--subset {train,test,all} --num N`` to a token list."""
    if subset == "all":
        toks = sorted(set(split["train"]) | set(split["test"]))
    else:
        toks = sorted(split[subset])
    if num is not None and num >= 0:
        toks = subset_from(toks, num, seed)
    return toks
