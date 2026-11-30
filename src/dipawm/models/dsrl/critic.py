from __future__ import annotations

import torch
from torch import nn


def _make_mlp(in_dim: int, hidden_dim: int, out_dim: int, num_layers: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    current = in_dim
    for _ in range(num_layers):
        layers.extend([nn.Linear(current, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU()])
        current = hidden_dim
    layers.append(nn.Linear(current, out_dim))
    return nn.Sequential(*layers)


class DsrlCritic(nn.Module):
    """Twin Q-networks for DSRL. Input is cat(features, noise_flat)."""

    def __init__(
        self,
        feature_dim: int,
        noise_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        in_dim = feature_dim + noise_dim
        self.q1 = _make_mlp(in_dim, hidden_dim, 1, num_layers)
        self.q2 = _make_mlp(in_dim, hidden_dim, 1, num_layers)

    def forward(self, features: torch.Tensor, noise_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([features, noise_flat], dim=-1)
        return self.q1(x), self.q2(x)

    def q_min(self, features: torch.Tensor, noise_flat: torch.Tensor) -> torch.Tensor:
        q1, q2 = self(features, noise_flat)
        return torch.min(q1, q2)
