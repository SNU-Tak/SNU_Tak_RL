"""PlanT-Flow: PlanT object-token encoder as condition net + PolicyFlow rectified-flow head.

self.model is a ModuleDict with the same keys as policyflow_torch ContinuousNormalizingFlow.model
("flow", "condition", "variance"), so a trained checkpoint drops into PolicyFlow RL via
    cnf.model.load_state_dict(lit.model.state_dict())

Optional stop/go flag (cfg.model.flow.stop_head): a sigmoid head on the plan tokens, trained with BCE on the expert's
stop command and a consistency loss between consecutive frames (0.25 s) whose expert label is the same. At run time
StopGate (hysteresis + min dwell) turns p_stop into a decision; in RL the flag is a Bernoulli policy trained with
stop_flag_ppo_loss next to PolicyFlow's trajectory update.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim.lr_scheduler import MultiStepLR

from policyflow_torch.modules import ConditionNetBase, FlowMlp, LearnableVariance

from model import HFLM


class PlanTCondition(ConditionNetBase):
    """PlanT batch dict -> condition embedding (B, cond_dim). Plan tokens of the transformer are the summary."""

    def __init__(self, cfg, cond_dim, stop_head=False):
        super().__init__()
        self.enc = HFLM(cfg.model.network, cfg)
        self.enc.wp_generator = None  # planning heads replaced by the flow head
        self.enc.path_generator = None
        n_plan = self.enc.wp_token.shape[0]
        self.proj = nn.Linear(n_plan * self.enc.n_embd, cond_dim)
        self.stop = nn.Linear(n_plan * self.enc.n_embd, 1) if stop_head else None  # stop/go logit

    def encode(self, batch):
        """-> condition embedding, forecast logits/targets, stop logit (B,) or None"""
        x, _, remove_idxs = self.enc.encode(batch)
        n_plan = self.enc.wp_token.shape[0]
        plan = x[:, :n_plan].flatten(1)
        logits, targets = self.enc.forecast(batch, x, remove_idxs)
        stop = self.stop(plan).squeeze(-1) if self.stop is not None else None
        return self.proj(plan), logits, targets, stop

    def forward(self, batch):
        return self.encode(batch)[0]


class LitPlanTFlow(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters()
        self.cfg = cfg
        self.cfg_train = cfg.model.training
        fcfg = cfg.model.flow
        self.path_len = cfg.model.waypoints.path_len
        self.wps_len = cfg.model.waypoints.wps_len
        # ponytail: fixed meter scale for x1 normalization; use dataset mean/std if flow loss plateaus high
        self.register_buffer(
            "act_scale",
            torch.tensor([fcfg.path_scale] * (2 * self.path_len) + [fcfg.wps_scale] * (2 * self.wps_len)),
        )
        self.x_dim = self.act_scale.numel()
        self.sample_steps = fcfg.sample_steps

        self.model = nn.ModuleDict({
            "flow": FlowMlp(self.x_dim, emb_dim=fcfg.cond_dim, activations=list(fcfg.activations),
                            hidden_dims=list(fcfg.hidden_dims)),
            "condition": PlanTCondition(cfg, fcfg.cond_dim, stop_head=fcfg.get("stop_head", False)),
            "variance": LearnableVariance(dims=self.x_dim).requires_grad_(False),  # used only by PolicyFlow RL
        })
        self.criterion_forecast = nn.CrossEntropyLoss(ignore_index=-999)

    # ---- action <-> normalized flow space ----
    def pack(self, path, wps):
        return torch.cat([path.flatten(1), wps.flatten(1)], 1) / self.act_scale

    def unpack(self, x):
        x = x * self.act_scale
        return x[:, :2 * self.path_len].view(-1, self.path_len, 2), x[:, 2 * self.path_len:].view(-1, self.wps_len, 2)

    @torch.no_grad()
    def sample(self, batch, x0=None, cond=None):
        """Midpoint ODE solve, same scheme as ContinuousNormalizingFlow.sample (uniform t in [0, 1])."""
        cond = self.model["condition"](batch) if cond is None else cond
        xt = torch.zeros(cond.shape[0], self.x_dim, device=cond.device) if x0 is None else x0
        ts = torch.linspace(0.0, 1.0, self.sample_steps + 1, device=cond.device)
        for i in range(self.sample_steps):
            t = ts[i].expand(cond.shape[0])
            dt = ts[i + 1] - ts[i]
            v = self.model["flow"](xt, t, cond)
            v = self.model["flow"](xt + v * dt / 2, t + dt / 2, cond)
            xt = xt + dt * v
        return self.unpack(xt)

    @torch.no_grad()
    def forward(self, batch):
        # Same output layout as LitHFLM so PlanT_agent works unchanged. x0=0 -> deterministic driving.
        # 4th element: {"p_stop": (B,)} when the stop head exists (LitHFLM puts attention maps there).
        cond, _, _, stop = self.model["condition"].encode(batch)
        path, wps = self.sample(batch, cond=cond)
        return None, None, (path, wps, None), (None if stop is None else {"p_stop": torch.sigmoid(stop)})

    def training_step(self, batch, batch_idx):
        path = batch["route"][..., :self.path_len, :]
        x1 = self.pack(path, batch["waypoints"])

        cond, logits, targets, stop = self.model["condition"].encode(batch)
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.shape[0], device=x1.device)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        loss_flow = F.mse_loss(self.model["flow"](xt, t, cond), x1 - x0)

        loss_forecast = torch.stack([
            self.criterion_forecast(logits[i], targets[i].squeeze()) for i in range(len(logits))
        ]).mean()
        loss_all = loss_flow + self.cfg.model.pre_training.forecastLoss_weight * loss_forecast
        logs = [("loss_flow", loss_flow), ("loss_forecast", loss_forecast)]

        if stop is not None:
            fcfg = self.cfg.model.flow
            loss_stop = F.binary_cross_entropy_with_logits(stop, batch["stop"])
            loss_all = loss_all + fcfg.get("stop_weight", 1.0) * loss_stop
            logs.append(("loss_stop", loss_stop))
            if fcfg.get("stop_consistency_weight", 0) > 0:  # batch rows (2k, 2k+1) = frames t, t+1 (NextFramePairs)
                p, y = torch.sigmoid(stop), batch["stop"]
                same = (y[0::2] == y[1::2]).float()  # don't smooth real expert transitions
                loss_cons = ((p[0::2] - p[1::2]) ** 2 * same).sum() / same.sum().clamp(min=1.0)
                loss_all = loss_all + fcfg.stop_consistency_weight * loss_cons
                logs.append(("loss_stop_consistency", loss_cons))
        logs.append(("loss_all", loss_all))

        bs = self.cfg_train.batch_size
        for name, val in logs:
            self.log(f"train/{name}", val, on_step=False, on_epoch=True, prog_bar=True,
                     sync_dist=self.cfg.gpus > 1, batch_size=bs)
        return loss_all

    def validation_step(self, batch, batch_idx):
        pass

    def configure_optimizers(self):
        enc = self.model["condition"].enc
        optimizer = enc.configure_optimizers(self.cfg_train)  # PlanT weight-decay groups for the encoder
        enc_params = {id(p) for p in enc.parameters()}  # everything else: flow, proj, stop head (variance is frozen)
        optimizer.add_param_group({
            "params": [p for p in self.model.parameters() if id(p) not in enc_params and p.requires_grad],
            "weight_decay": 0.0,
        })
        scheduler = MultiStepLR(optimizer, milestones=[self.cfg.lrDecay_epoch, self.cfg.lrDecay_epoch + 10], gamma=0.1)
        return [optimizer], [scheduler]

    def on_after_backward(self):
        torch.nn.utils.clip_grad_norm_(self.parameters(), self.cfg_train.grad_norm_clip)


class StopGate:
    """p_stop -> stop decision with hysteresis (enter > enter_th, leave < leave_th) and a minimum dwell of
    `min_dwell` ticks between switches (10 = 0.5 s at 20 Hz), so the flag cannot flicker tick to tick."""

    def __init__(self, enter_th=0.6, leave_th=0.4, min_dwell=10):
        self.enter_th, self.leave_th, self.min_dwell = enter_th, leave_th, min_dwell
        self.stopped, self.held = False, min_dwell

    def __call__(self, p_stop):
        self.held += 1
        if self.held >= self.min_dwell:
            want = p_stop >= self.leave_th if self.stopped else p_stop > self.enter_th
            if want != self.stopped:
                self.stopped, self.held = want, 0
        return self.stopped


def stop_flag_ppo_loss(new_logit, old_logit, flag, advantage, clip=0.2):
    """PPO clipped surrogate for the stop flag as a Bernoulli policy (RL option b). flag: sampled 0/1 action,
    old_logit: logit of the behaviour policy at sampling time. Add to PolicyFlow's trajectory loss."""
    logp_new = -F.binary_cross_entropy_with_logits(new_logit, flag, reduction="none")
    logp_old = -F.binary_cross_entropy_with_logits(old_logit, flag, reduction="none")
    ratio = torch.exp(logp_new - logp_old.detach())
    return -torch.min(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()
