from __future__ import annotations

import torch
from torch import nn

from dipawm.data.schemas import FlowActionInfo
from dipawm.models.dynamics.meanflow import TimestepEmbedder, modulate


class BaselineFlowPolicyBlock(nn.Module):
    """AdaLN self-attention block without cross-attention to world-model context."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_dim),
        )
        self.ada_mod = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 5 * hidden_dim))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_sa, scale_sa, gate_sa, shift_mlp, scale_mlp = self.ada_mod(cond).chunk(5, dim=-1)
        sa_in = modulate(self.norm1(x), shift_sa, scale_sa)
        sa_out, _ = self.self_attn(sa_in, sa_in, sa_in, need_weights=False)
        x = x + gate_sa.unsqueeze(1) * sa_out
        x = x + self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class BaselineFlowPolicy(nn.Module):
    """Flow-matching policy for direct environment training without a world model.

    Conditions on (current_state, flow timestep) only — no cross-attention to context tokens.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 512,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        action_horizon: int = 4,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim

        self.noisy_action_proj = nn.Linear(act_dim, hidden_dim)
        self.pos_embedding = nn.Embedding(action_horizon, hidden_dim)
        self.t_embedder = TimestepEmbedder(hidden_dim)
        self.state_proj = nn.Linear(obs_dim, hidden_dim)
        self.cond_proj = nn.Linear(2 * hidden_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [BaselineFlowPolicyBlock(hidden_dim=hidden_dim, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.output_head = nn.Linear(hidden_dim, act_dim)

    def _get_cond(self, current_state: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.t_embedder(t)
        s_emb = self.state_proj(current_state)
        return self.cond_proj(torch.cat([t_emb, s_emb], dim=-1))

    def forward(
        self,
        current_state: torch.Tensor,
        noisy_actions: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        H = noisy_actions.shape[1]
        positions = torch.arange(H, device=noisy_actions.device)
        x = self.noisy_action_proj(noisy_actions) + self.pos_embedding(positions)
        cond = self._get_cond(current_state, t)
        for block in self.blocks:
            x = block(x, cond)
        return self.output_head(x)

    def compute_flow_matching_loss(
        self,
        current_state: torch.Tensor,
        target_actions: torch.Tensor,
        eps: torch.Tensor,
        t: torch.Tensor,
        reduce_samples: bool = False,
    ) -> torch.Tensor:
        if eps.ndim != 4:
            raise ValueError("eps must have shape [B, S, K, act_dim].")
        if t.ndim != 3:
            raise ValueError("t must have shape [B, S, 1].")

        batch_size, sample_count, horizon, act_dim = eps.shape
        if target_actions.shape != (batch_size, horizon, act_dim):
            raise ValueError("target_actions must have shape [B, K, act_dim].")

        expanded_actions = target_actions.unsqueeze(1).expand(batch_size, sample_count, horizon, act_dim)
        noisy_actions = (1.0 - t.unsqueeze(-1)) * expanded_actions + t.unsqueeze(-1) * eps
        target_velocity = eps - expanded_actions

        expanded_state = (
            current_state.unsqueeze(1)
            .expand(batch_size, sample_count, current_state.shape[-1])
            .reshape(batch_size * sample_count, -1)
        )
        t_flat = t.reshape(batch_size * sample_count)

        pred_velocity = self(
            current_state=expanded_state,
            noisy_actions=noisy_actions.reshape(batch_size * sample_count, horizon, act_dim),
            t=t_flat,
        )
        loss = (
            (pred_velocity - target_velocity.reshape(batch_size * sample_count, horizon, act_dim)) ** 2
        ).mean(dim=(-1, -2))
        loss = loss.reshape(batch_size, sample_count)
        return loss.mean(dim=-1) if reduce_samples else loss

    @torch.no_grad()
    def sample_action_chunk(
        self,
        current_state: torch.Tensor,
        horizon: int,
        num_steps: int = 8,
        deterministic: bool = False,
    ) -> torch.Tensor:
        if horizon <= 0:
            raise ValueError("horizon must be positive.")
        if num_steps <= 0:
            raise ValueError("num_steps must be positive.")

        batch_size = current_state.shape[0]
        device = current_state.device
        noisy_actions = torch.zeros(batch_size, horizon, self.act_dim, device=device)
        if not deterministic:
            noisy_actions = torch.randn_like(noisy_actions)

        time_steps = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
        for step in range(num_steps):
            t_cur = time_steps[step]
            t_next = time_steps[step + 1]
            t = torch.full((batch_size,), t_cur, device=device)
            pred_velocity = self(current_state=current_state, noisy_actions=noisy_actions, t=t)
            noisy_actions = noisy_actions - (t_cur - t_next) * pred_velocity
        return noisy_actions

    @torch.no_grad()
    def sample_action_chunk_from_noise(
        self,
        current_state: torch.Tensor,
        initial_noise: torch.Tensor,
        num_steps: int = 8,
    ) -> torch.Tensor:
        """Run the ODE from a pre-specified initial noise (t=1 → t=0)."""
        device = initial_noise.device
        batch_size = initial_noise.shape[0]
        noisy_actions = initial_noise
        time_steps = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
        for step in range(num_steps):
            t_cur = time_steps[step]
            t_next = time_steps[step + 1]
            t = torch.full((batch_size,), t_cur, device=device)
            pred_velocity = self(current_state=current_state, noisy_actions=noisy_actions, t=t)
            noisy_actions = noisy_actions - (t_cur - t_next) * pred_velocity
        return noisy_actions

    @torch.no_grad()
    def sample_action_chunk_with_info(
        self,
        current_state: torch.Tensor,
        horizon: int,
        sample_count: int,
        num_steps: int = 8,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, FlowActionInfo]:
        if horizon <= 0:
            raise ValueError("horizon must be positive.")

        batch_size = current_state.shape[0]
        device = current_state.device
        action_chunk = self.sample_action_chunk(current_state, horizon, num_steps, deterministic)

        t = torch.rand(batch_size, sample_count, 1, device=device)
        eps = torch.randn(batch_size, sample_count, horizon, self.act_dim, device=device)
        initial_flow_loss = self.compute_flow_matching_loss(
            current_state=current_state,
            target_actions=action_chunk,
            eps=eps,
            t=t,
            reduce_samples=False,
        )
        return action_chunk, FlowActionInfo(loss_eps=eps, loss_t=t, initial_flow_loss=initial_flow_loss)
