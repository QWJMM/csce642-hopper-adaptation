"""Phase-2 networks: the shared 1-D CNN history encoder, M2 (history_mlp) and M4 (rma) agents.

All agents expose the same interface as ppo.Agent, so the PPO code is unchanged:
    get_value(x), get_action_and_value(x, action=None), act_deterministic(x), spec()
where x is the NORMALIZED flat observation laid out as described by envs.wrappers.ObsLayout.

The HistoryEncoder is used, with identical constructor arguments, for
    * M2: the actor's and the critic's history encoders (two separate instances, Ni et al. 2022);
    * M4: the adaptation module phi (phase 2).
That identity is the core control of the study and is asserted in tests.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from dr_adapt.algos.ppo import Agent, mlp
from dr_adapt.envs.wrappers import ObsLayout


class HistoryEncoder(nn.Module):
    """RMA-style temporal encoder (Kumar et al., RSS 2021, adaptation module):

    per-step linear embedding of [obs_i, action_i, mask_i] -> 3 x Conv1d over time -> linear.
    Padded steps are zero (see LayoutObsNormalizer) and additionally flagged by the mask channel.
    Conv stack (kernel, stride): (8, 4), (5, 1), (5, 1); needs history_len >= 40.

    conv_impl selects how the SAME Conv1d layers (same parameters, same function) are computed:
        "im2col" (default): unfold + one matrix multiply per layer -- ~5x faster forward+backward on
                  CPU builds without oneDNN (e.g. macOS arm64); results equal "native" up to float32
                  rounding (max |diff| ~1e-7 per layer), not bit-for-bit.
        "native": torch.nn.functional.conv1d (the original implementation).
    """

    CONV_IMPLS = ("im2col", "native")

    def __init__(self, layout: ObsLayout, out_dim: int = 8, embed_dim: int = 32, channels: int = 32,
                 conv_impl: str = "im2col"):
        super().__init__()
        if layout.history_len < 40:
            raise ValueError("HistoryEncoder conv stack needs history_len >= 40")
        if conv_impl not in self.CONV_IMPLS:
            raise ValueError(f"conv_impl must be one of {self.CONV_IMPLS}")
        self.layout, self.out_dim, self.conv_impl = layout, out_dim, conv_impl
        in_ch = layout.step_dim + 1  # + mask channel
        self.embed = nn.Sequential(nn.Linear(in_ch, embed_dim), nn.ReLU())
        self.conv = nn.Sequential(
            nn.Conv1d(embed_dim, channels, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=5, stride=1), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=5, stride=1), nn.ReLU(),
        )
        with torch.no_grad():
            n_flat = self.conv(torch.zeros(1, embed_dim, layout.history_len)).numel()
        self.head = nn.Linear(n_flat, out_dim)

    def history_input(self, x: torch.Tensor) -> torch.Tensor:
        """(B, total_dim) -> (B, H, step_dim + 1): the ONLY part of x the encoder can see."""
        L = self.layout
        hist = x[:, L.hist].reshape(x.shape[0], L.history_len, L.step_dim)
        mask = x[:, L.mask].unsqueeze(-1)
        return torch.cat([hist * mask, mask], dim=-1)

    @staticmethod
    def _conv1d_im2col(conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
        """Same result as conv(x) (up to float rounding): gather the receptive fields, then one GEMM."""
        k, s = conv.kernel_size[0], conv.stride[0]
        cols = x.unfold(2, k, s)                                              # (B, C, L', k)
        cols = cols.permute(0, 2, 1, 3).reshape(x.shape[0], cols.shape[2], -1)  # (B, L', C*k)
        y = cols @ conv.weight.reshape(conv.out_channels, -1).T + conv.bias   # (B, L', out)
        return y.transpose(1, 2)                                              # (B, out, L')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(self.history_input(x)).transpose(1, 2)  # (B, embed, H)
        if self.conv_impl == "native":
            h = self.conv(h)
        else:
            for layer in self.conv:
                h = self._conv1d_im2col(layer, h) if isinstance(layer, nn.Conv1d) else layer(h)
        return self.head(h.flatten(1))


class _GaussianPolicyMixin:
    """Shared Gaussian-policy plumbing; subclasses implement policy_input / value_input."""

    def get_value(self, x):
        return self.critic(self.value_input(x))

    def get_action_and_value(self, x, action=None):
        mean = self.actor_mean(self.policy_input(x))
        std = torch.exp(self.actor_logstd.expand_as(mean))
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(1), dist.entropy().sum(1), self.get_value(x)

    @torch.no_grad()
    def act_deterministic(self, x):
        return self.actor_mean(self.policy_input(x))


class HistoryAgent(_GaussianPolicyMixin, nn.Module):
    """M2 history_mlp: policy/critic input = [current obs, encoder(history)] (8-d), no e.

    Options (defaults = the original M2):
        encoder_lr:     learning rate of the two history encoders (a separate Adam parameter group,
                        annealed like the main one); None = same group / rate as the MLPs.
        freeze_encoder: keep both encoders at their random initialisation (no gradient) -- the
                        "history_mlp_frozen" control: extra history inputs without learning them.
    """

    def __init__(self, layout: dict, act_dim: int, hidden_sizes=(64, 64), latent_dim: int = 8,
                 embed_dim: int = 32, channels: int = 32, conv_impl: str = "im2col",
                 encoder_lr: float | None = None, freeze_encoder: bool = False):
        super().__init__()
        if freeze_encoder and encoder_lr is not None:
            raise ValueError("encoder_lr has no effect with freeze_encoder=True")
        self.layout = ObsLayout.from_dict(layout)
        self.encoder_lr, self.freeze_encoder = encoder_lr, freeze_encoder
        self._kwargs = dict(layout=self.layout.to_dict(), act_dim=act_dim, hidden_sizes=list(hidden_sizes),
                            latent_dim=latent_dim, embed_dim=embed_dim, channels=channels, conv_impl=conv_impl,
                            encoder_lr=encoder_lr, freeze_encoder=freeze_encoder)
        enc = dict(out_dim=latent_dim, embed_dim=embed_dim, channels=channels, conv_impl=conv_impl)
        self.actor_encoder = HistoryEncoder(self.layout, **enc)
        self.critic_encoder = HistoryEncoder(self.layout, **enc)
        in_dim = self.layout.base_dim + latent_dim
        self.critic = mlp(in_dim, list(hidden_sizes), 1, out_std=1.0)
        self.actor_mean = mlp(in_dim, list(hidden_sizes), act_dim, out_std=0.01)
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))
        if freeze_encoder:
            for p in self.encoder_parameters():
                p.requires_grad_(False)

    def encoder_parameters(self) -> list:
        return [*self.actor_encoder.parameters(), *self.critic_encoder.parameters()]

    def optimizer_param_groups(self, lr: float):
        """None = one group for everything (original behaviour); else [MLPs @ lr, encoders @ encoder_lr]."""
        if self.encoder_lr is None:
            return None
        enc = {id(p) for p in self.encoder_parameters()}
        return [{"params": [p for p in self.parameters() if id(p) not in enc], "lr": lr},
                {"params": self.encoder_parameters(), "lr": self.encoder_lr}]

    def policy_input(self, x):
        return torch.cat([x[:, self.layout.base], self.actor_encoder(x)], dim=1)

    def value_input(self, x):
        return torch.cat([x[:, self.layout.base], self.critic_encoder(x)], dim=1)

    def spec(self) -> dict:
        return {"kind": "history", "kwargs": dict(self._kwargs)}


class RMAAgent(_GaussianPolicyMixin, nn.Module):
    """M4 rma: policy/critic input = [current obs, z].

    z_source selects where z comes from:
        "true"  : z = mu(e)            (phase 1 training; rma_true_z evaluation)
        "hat"   : z_hat = phi(history) (phase 2 data collection; deployment / normal evaluation)
        "const" : z = mu(e_nominal)    (rma_const_z evaluation)
    mu is shared by actor and critic (critic only matters in phase 1).
    """

    Z_SOURCES = ("true", "hat", "const")

    def __init__(self, layout: dict, act_dim: int, e_nominal, hidden_sizes=(64, 64), latent_dim: int = 8,
                 mu_hidden=(64, 64), embed_dim: int = 32, channels: int = 32, conv_impl: str = "im2col"):
        super().__init__()
        self.layout = ObsLayout.from_dict(layout)
        if self.layout.e_dim == 0:
            raise ValueError("RMAAgent needs e in the observation layout")
        self._kwargs = dict(layout=self.layout.to_dict(), act_dim=act_dim, e_nominal=[float(v) for v in e_nominal],
                            hidden_sizes=list(hidden_sizes), latent_dim=latent_dim, mu_hidden=list(mu_hidden),
                            embed_dim=embed_dim, channels=channels, conv_impl=conv_impl)
        self.mu = mlp(self.layout.e_dim, list(mu_hidden), latent_dim, out_std=1.0)
        self.adapt = HistoryEncoder(self.layout, out_dim=latent_dim, embed_dim=embed_dim, channels=channels,
                                    conv_impl=conv_impl)
        in_dim = self.layout.base_dim + latent_dim
        self.critic = mlp(in_dim, list(hidden_sizes), 1, out_std=1.0)
        self.actor_mean = mlp(in_dim, list(hidden_sizes), act_dim, out_std=0.01)
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))
        self.register_buffer("e_nominal", torch.as_tensor(list(e_nominal), dtype=torch.float32))
        self.z_source = "true"

    # --- latent -----------------------------------------------------------------------------
    def z_true(self, x):
        return self.mu(x[:, self.layout.e])

    def z_hat(self, x):
        return self.adapt(x)

    def z(self, x):
        if self.z_source == "true":
            return self.z_true(x)
        if self.z_source == "hat":
            return self.z_hat(x)
        if self.z_source == "const":
            return self.mu(self.e_nominal.expand(x.shape[0], -1))
        raise ValueError(f"z_source must be one of {self.Z_SOURCES}, got {self.z_source!r}")

    @torch.no_grad()
    def z_pair(self, x):
        """(z_hat, z) for diagnostics; never used as policy input."""
        return self.z_hat(x), self.z_true(x)

    @torch.no_grad()
    def z_error(self, x):
        """Per-sample MSE between z_hat = phi(history) and z = mu(e)."""
        return ((self.z_hat(x) - self.z_true(x)) ** 2).mean(dim=1)

    def policy_input(self, x):
        return torch.cat([x[:, self.layout.base], self.z(x)], dim=1)

    value_input = policy_input

    def policy_parameters(self):
        """Everything trained in phase 1 (frozen in phase 2)."""
        return [*self.mu.parameters(), *self.actor_mean.parameters(), *self.critic.parameters(), self.actor_logstd]

    def freeze_policy(self) -> None:
        for p in self.policy_parameters():
            p.requires_grad_(False)

    def spec(self) -> dict:
        return {"kind": "rma", "kwargs": dict(self._kwargs)}


def build_agent(spec: dict) -> nn.Module:
    kind, kw = spec["kind"], spec["kwargs"]
    if kind == "mlp":
        return Agent(**kw)
    if kind == "history":
        return HistoryAgent(**kw)
    if kind == "rma":
        return RMAAgent(**kw)
    raise ValueError(f"unknown agent kind {kind!r}")
