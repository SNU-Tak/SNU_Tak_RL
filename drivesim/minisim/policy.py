"""The network. BC and PPO use the same one: 3 hidden layers of 256 units, tanh, separate critic.

The actor outputs the mean of a Gaussian over the normalised action; its standard deviation is a
learned parameter, not a function of the observation. Behaviour cloning trains the mean only and
ignores the critic; PPO trains all three.
"""
import torch
import torch.nn as nn

from .config import SimConfig
from .obs import obs_dim


def mlp(n_in, n_out, hidden, layers, gain_out=0.01):
    mods, d = [], n_in
    for _ in range(layers):
        lin = nn.Linear(d, hidden)
        nn.init.orthogonal_(lin.weight, 2.0 ** 0.5)
        nn.init.zeros_(lin.bias)
        mods += [lin, nn.Tanh()]
        d = hidden
    out = nn.Linear(d, n_out)
    nn.init.orthogonal_(out.weight, gain_out)
    nn.init.zeros_(out.bias)
    mods.append(out)
    return nn.Sequential(*mods)


class ActorCritic(nn.Module):
    def __init__(self, n_obs, n_act=2, hidden=256, layers=3, init_std=0.2):
        super().__init__()
        self.hparams = {"n_obs": int(n_obs), "n_act": int(n_act), "hidden": int(hidden),
                        "layers": int(layers), "init_std": float(init_std)}
        self.actor = mlp(n_obs, n_act, hidden, layers, gain_out=0.01)
        self.critic = mlp(n_obs, 1, hidden, layers, gain_out=1.0)
        self.log_std = nn.Parameter(torch.full((n_act,), float(torch.log(torch.tensor(init_std)))))

    # ------------------------------------------------------------------ use
    def mean(self, obs):
        return self.actor(obs)

    def act_mean(self, obs):
        """The deterministic policy: the mean, clipped to the action box."""
        with torch.no_grad():
            return self.actor(obs).clamp(-1.0, 1.0)

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())

    def act(self, obs):
        """Return the raw Gaussian sample, its log-probability, and the value.

        Keep this raw sample in the PPO buffer. Clip only the action sent to the
        environment so that collection and update evaluate the same random variable.
        """
        with torch.no_grad():
            d = self.dist(obs)
            a = d.sample()
            return a, d.log_prob(a).sum(-1), self.critic(obs).squeeze(-1)

    def evaluate(self, obs, act):
        d = self.dist(obs)
        return d.log_prob(act).sum(-1), d.entropy().sum(-1), self.critic(obs).squeeze(-1)

    def value(self, obs):
        with torch.no_grad():
            return self.critic(obs).squeeze(-1)

    # ------------------------------------------------------------------ checkpoints
    def save(self, path, sim_cfg=None, extra=None):
        torch.save({"state_dict": self.state_dict(), "hparams": self.hparams,
                    "sim_cfg": (sim_cfg or SimConfig()).to_dict(),
                    "extra": extra or {}}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        """Returns (model, checkpoint). The checkpoint carries the simulator it was trained in."""
        ck = torch.load(path, map_location=device, weights_only=True)
        h = ck["hparams"]
        m = cls(h["n_obs"], h["n_act"], h["hidden"], h["layers"], h["init_std"])
        m.load_state_dict(ck["state_dict"])
        m.to(device)
        return m, ck

    @classmethod
    def for_cfg(cls, cfg, hidden=256, layers=3, init_std=0.2):
        return cls(obs_dim(cfg), 2, hidden, layers, init_std)
