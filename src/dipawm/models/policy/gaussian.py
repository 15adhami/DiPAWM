from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Normal

from dipawm.data.schemas import PolicyCondition


class GaussianPolicy(nn.Module):
    """Simple Gaussian actor for Stage 1 warmup."""

    def __init__(self, obs_dim: int, hidden_dim: int, act_dim: int, log_std_min: float = -5.0, log_std_max: float = 2.0) -> None:
        super().__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.state_proj = nn.Linear(obs_dim, hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.log_std_head = nn.Linear(hidden_dim, act_dim)
        # persistent=False: moves with .to(device) but excluded from state_dict
        # so old checkpoints without these keys still load cleanly.
        self.register_buffer('action_low', None, persistent=False)
        self.register_buffer('action_high', None, persistent=False)

    def forward(self, condition: PolicyCondition) -> tuple[torch.Tensor, torch.Tensor]:
        if condition.context.pooled is None:
            raise ValueError("GaussianPolicy requires a pooled context representation.")
        x = torch.cat([self.state_proj(condition.current_state), condition.context.pooled], dim=-1)
        hidden = self.net(x)
        mean = torch.tanh(self.mean_head(hidden))
        raw = self.log_std_head(hidden)
        log_std = self.log_std_min + (self.log_std_max - self.log_std_min) * torch.sigmoid(raw + 2.0)
        return mean, log_std

    def distribution(self, condition: PolicyCondition) -> Normal:
        mean, log_std = self(condition)
        return Normal(mean, log_std.exp())

    def set_action_bounds(self, action_low: torch.Tensor, action_high: torch.Tensor) -> None:
        self.register_buffer('action_low', action_low, persistent=False)
        self.register_buffer('action_high', action_high, persistent=False)

    def sample(self, condition: PolicyCondition, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample an action from the policy.

        Returns (clipped_action, raw_action, log_prob, entropy).

        ``raw_action`` is the pre-clip Gaussian sample; ``log_prob`` is evaluated
        on it.  Callers that need the policy gradient (REINFORCE, direct PG) must
        recompute log_prob against ``raw_action``, not the clipped version —
        log N(boundary; mean, std) becomes astronomically negative when the policy
        mean drifts outside the action bounds, destabilising the gradient.
        """
        dist = self.distribution(condition)
        raw_action = dist.mean if deterministic else dist.rsample()
        # Evaluate log_prob on the raw (pre-clip) sample — see docstring.
        log_prob = dist.log_prob(raw_action).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        clipped_action = raw_action.clamp(min=self.action_low, max=self.action_high) if self.action_low is not None else raw_action
        return clipped_action, raw_action, log_prob, entropy
