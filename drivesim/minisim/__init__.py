"""minisim: a small closed-loop driving simulator using structured state observations.

The ego is driven by a policy at 10 Hz; every other agent replays its log, which is nuPlan's
non-reactive setting. Thousands of scenarios step together as tensor operations, so behaviour
cloning and PPO both run on a laptop CPU.

    from minisim import SimConfig, VecEnv, load_scenario
    from minisim.data import load_subset, read_split
    from minisim.rollout import run_episodes, summarize, torch_policy

``env.py`` holds the step.
"""
from .config import ActionConfig, ObsConfig, RewardConfig, SimConfig
from .data import (ScenarioBank, dataset_seed, load_subset, read_split, scenario_files,
                   subset_from, write_split)
from .env import VecEnv
from .obs import AGENT_FEATS, obs_dim
from .policy import ActorCritic
from .scenario import ScenarioProc, load_scenario, save_scenario

__version__ = "1.0"

__all__ = [
    "ActionConfig", "ObsConfig", "RewardConfig", "SimConfig",
    "ScenarioBank", "dataset_seed", "load_subset", "read_split", "scenario_files", "subset_from",
    "write_split",
    "VecEnv", "AGENT_FEATS", "obs_dim", "ActorCritic", "ScenarioProc", "load_scenario",
    "save_scenario",
]
