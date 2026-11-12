"""Shared fixtures: a small generated scenario set, built once per test session."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from minisim import SimConfig
from minisim.data import load_subset
from minisim.synth import generate

torch.set_num_threads(2)


@pytest.fixture(scope="session")
def cfg():
    return SimConfig()


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("scenarios")
    generate(str(d), counts={"follow": 2, "stop": 2, "cutin": 2, "overtake": 1, "free": 1},
             seed=7, verbose=False, n_roads=3)
    return str(d)


@pytest.fixture(scope="session")
def bank(data_dir, cfg):
    return load_subset(data_dir, None, cfg, "cpu", verbose=False)


@pytest.fixture(scope="session")
def ids(bank):
    return np.arange(bank.S)


@pytest.fixture
def judge_bank(bank):
    """The shared bank, with its agent tensors restored afterwards.

    The judge tests place an agent exactly where they need it; without this the session-scoped
    bank would stay modified for every later test.
    """
    keys = ("agents", "agents_valid", "agents_size", "agents_type")
    saved = {k: getattr(bank, k).clone() for k in keys}
    yield bank
    for k, v in saved.items():
        setattr(bank, k, v)
