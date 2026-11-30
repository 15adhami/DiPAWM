from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal


def _make_mlp(in_dim: int, hidden_dim: int, out_dim: int, num_layers: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    current = in_dim
    for _ in range(num_layers):
        layers.extend([nn.Linear(current, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU()])
        current = hidden_dim
    layers.append(nn.Linear(current, out_dim))
    return nn.Sequential(*layers)


class DsrlActor(nn.Module):
    """SAC actor that outputs initial ODE noise for the flow-matching policy.

    Outputs noise in [-action_magnitude, action_magnitude]^(action_horizon * act_dim)
    via a tanh-squashed Gaussian with reparameterized sampling and correct log prob.
    """

    def __init__(
        self,
        feature_dim: int,
        action_horizon: int,
        act_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 3,
        action_magnitude: float = 1.5,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
    ) -> None:
        super().__init__()
        self.action_horizon = action_horizon
        self.act_dim = act_dim
        self.noise_dim = action_horizon * act_dim
        self.action_magnitude = action_magnitude
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.net = _make_mlp(feature_dim, hidden_dim, 2 * self.noise_dim, num_layers)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(features)
        mean, log_std = out.chunk(2, dim=-1)
        log_std = log_std.clamp(self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (noise_flat [B, noise_dim], log_prob [B])."""
        mean, log_std = self(features)
        std = log_std.exp()
        raw = mean + std * torch.randn_like(mean)
        noise_flat = self.action_magnitude * torch.tanh(raw)
        # log prob of tanh-squashed Gaussian
        log_prob = Normal(mean, std).log_prob(raw).sum(-1)
        log_prob = log_prob - (2.0 * (math.log(2) - raw - F.softplus(-2.0 * raw))).sum(-1)
        log_prob = log_prob - math.log(self.action_magnitude) * self.noise_dim
        return noise_flat, log_prob

    def log_prob_from_noise(self, features: torch.Tensor, noise_flat: torch.Tensor) -> torch.Tensor:
        """Compute log prob of stored noise_flat given current network parameters."""
        mean, log_std = self(features)
        std = log_std.exp()
        # Invert tanh: raw = atanh(noise / action_magnitude)
        raw = torch.atanh((noise_flat / self.action_magnitude).clamp(-0.9999, 0.9999))
        log_prob = Normal(mean, std).log_prob(raw).sum(-1)
        log_prob = log_prob - (2.0 * (math.log(2) - raw - F.softplus(-2.0 * raw))).sum(-1)
        log_prob = log_prob - math.log(self.action_magnitude) * self.noise_dim
        return log_prob
