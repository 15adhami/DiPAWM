from __future__ import annotations

import torch
from torch import nn

from dipawm.data.schemas import PolicyCondition
from dipawm.symlog import SymLogTwoHotLoss


class ValueModel(nn.Module):
    """State-value model for imagined actor-critic updates.

    Predicts a distribution over 255 symlog-spaced bins (DreamerV3 / STORM style).
    forward() returns raw logits [B, num_bins].
    predict() returns the mean value under that distribution (SymLogTwoHotLoss.decode).
    loss() computes the symlog two-hot cross-entropy against scalar targets.
    """

    def __init__(
        self,
        obs_dim: int,
        hidden_dim: int,
        num_bins: int = 255,
        lower_bound: float = -20.0,
        upper_bound: float = 20.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.state_proj = nn.Linear(obs_dim, hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_bins),
        )
        # Zero-init the logits layer so the untrained critic starts at a uniform
        # bin distribution, which decodes to exactly 0 (DreamerV3 value head:
        # outscale=0.0). Without this, default init gives a nonzero logit spread
        # that the exponentially-spaced symexp bins amplify into a huge natural-
        # space value, seeding a self-reinforcing bootstrap divergence at cold start.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self._two_hot = SymLogTwoHotLoss(num_bins, lower_bound, upper_bound, label_smoothing)

    def forward(self, condition: PolicyCondition) -> torch.Tensor:
        if condition.context.pooled is None:
            raise ValueError("ValueModel requires a pooled context representation.")
        x = torch.cat([self.state_proj(condition.current_state), condition.context.pooled], dim=-1)
        return self.net(x)  # [B, num_bins]

    def predict(self, condition: PolicyCondition) -> torch.Tensor:
        """Return natural-space value estimate decoded from the bin distribution."""
        return self._two_hot.decode(self(condition))  # [B, 1]

    def loss(self, condition: PolicyCondition, targets: torch.Tensor) -> torch.Tensor:
        """Symlog two-hot cross-entropy loss against scalar targets, reduced to a scalar."""
        return self._two_hot(self(condition), targets).mean()
