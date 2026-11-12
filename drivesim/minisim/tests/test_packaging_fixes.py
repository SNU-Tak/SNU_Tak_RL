"""Regression checks for issues found while preparing the student package."""
import pytest
import torch

from minisim import ActorCritic, VecEnv
from minisim.data import load_subset


def test_ppo_sample_logprob_matches_update_outside_action_box():
    """Before any update, the PPO probability ratio must be one even after saturation."""
    model = ActorCritic(3, hidden=8, layers=1, init_std=0.1)
    with torch.no_grad():
        for p in model.actor.parameters():
            p.zero_()
        model.actor[-1].bias.fill_(3.0)
    obs = torch.zeros(16, 3)
    action, old_logp, _ = model.act(obs)
    assert (action > 1.0).all()
    new_logp, _, _ = model.evaluate(obs, action)
    assert torch.allclose((new_logp - old_logp).exp(), torch.ones(16), atol=1e-6)
    assert not torch.allclose(model.evaluate(obs, action.clamp(-1, 1))[0], old_logp)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware unavailable")
def test_cuda_reset_accepts_tensor_ids(data_dir, cfg):
    bank = load_subset(data_dir, None, cfg, "cuda", verbose=False)
    ids = torch.arange(bank.S, device="cuda")
    env = VecEnv(bank, cfg, scenario_ids=ids, auto_reset=False)
    obs = env.reset(ids)
    assert obs.is_cuda and obs.shape[0] == bank.S
