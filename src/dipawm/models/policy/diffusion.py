from __future__ import annotations

import math

import torch
from torch import nn

from dipawm.data.schemas import ContextEncoding, FlowActionInfo, PolicyCondition
from dipawm.models.dynamics.meanflow import TimestepEmbedder, modulate


class SelfAttnAdaLNBlock(nn.Module):
    """AdaLN self-attention + FFN block, no cross-attention.

    Mirrors AdaLNBlock's self-attention/FFN branches (dipawm/models/dynamics/meanflow.py)
    minus the cross-attention-to-actions branch, since the policy has no analogous
    token stream to cross-attend to here — context and current-state condition the
    sequence directly as prefix tokens instead.
    """

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True, dropout=dropout)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)
        self.ada_mod = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim))
        # Zero-init: all gates start at 0 → every residual branch contributes nothing at init,
        # matching AdaLNBlock's stability pattern.
        nn.init.zeros_(self.ada_mod[-1].weight)
        nn.init.zeros_(self.ada_mod[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_self, scale_self, gate_self, shift_mlp, scale_mlp, gate_mlp = self.ada_mod(cond).chunk(6, dim=-1)

        self_in = modulate(self.norm1(x), shift_self, scale_self)
        self_out, _ = self.self_attn(self_in, self_in, self_in, need_weights=False)
        x = x + gate_self.unsqueeze(1) * self.dropout(self_out)

        x = x + gate_mlp.unsqueeze(1) * self.dropout(self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp)))
        return x


class DiffusionPolicy(nn.Module):
    """Action-chunk flow-matching policy conditioned on frozen context.

    Context conditioning mirrors MeanFlowDynamicsAdapter: context.pooled and the
    current state are projected and prepended as prefix tokens, consumed via
    self-attention alongside the noisy action tokens — no cross-attention.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 512,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim

        self.h_proj = nn.Linear(hidden_dim, hidden_dim)
        self.current_state_proj = nn.Linear(obs_dim, hidden_dim)
        self.noisy_action_proj = nn.Linear(act_dim, hidden_dim)
        self.action_pos_embed = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.t_embedder = TimestepEmbedder(hidden_dim)
        self.blocks = nn.ModuleList(
            [
                SelfAttnAdaLNBlock(hidden_dim=hidden_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.output_head = nn.Linear(hidden_dim, act_dim)
        # Zero-init, matching MeanFlowDynamicsAdapter's output heads: with all block
        # gates also starting at 0, the network predicts exactly zero velocity at init.
        nn.init.zeros_(self.output_head.weight)
        nn.init.zeros_(self.output_head.bias)

    def forward(
        self,
        condition: PolicyCondition,
        noisy_actions: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        h_token = self.h_proj(condition.context.pooled).unsqueeze(1)          # [B, 1, hidden_dim]
        state_token = self.current_state_proj(condition.current_state).unsqueeze(1)  # [B, 1, hidden_dim]
        action_tokens = self.noisy_action_proj(noisy_actions) + self.action_pos_embed

        x = torch.cat([h_token, state_token, action_tokens], dim=1)  # [B, 2+K, hidden_dim]
        cond = self.t_embedder(t)

        for block in self.blocks:
            x = block(x=x, cond=cond)

        return self.output_head(x[:, 2:, :])

    def compute_flow_matching_loss(
        self,
        condition: PolicyCondition,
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
            raise ValueError("target_actions shape must match [B, K, act_dim].")

        expanded_actions = target_actions.unsqueeze(1).expand(batch_size, sample_count, horizon, act_dim)
        noisy_actions = (1.0 - t.unsqueeze(-1)) * expanded_actions + t.unsqueeze(-1) * eps
        target_velocity = eps - expanded_actions

        expanded_condition = PolicyCondition(
            context=_expand_context_encoding(condition.context, sample_count),
            current_state=condition.current_state.unsqueeze(1)
            .expand(batch_size, sample_count, condition.current_state.shape[-1])
            .reshape(batch_size * sample_count, -1),
        )
        pred_velocity = self(
            expanded_condition,
            noisy_actions=noisy_actions.reshape(batch_size * sample_count, horizon, act_dim),
            t=t.reshape(batch_size * sample_count),
        )
        loss = ((pred_velocity - target_velocity.reshape(batch_size * sample_count, horizon, act_dim)) ** 2).mean(dim=(-1, -2))
        loss = loss.reshape(batch_size, sample_count)
        return loss.mean(dim=-1) if reduce_samples else loss

    @torch.no_grad()
    def sample_action_chunk_with_info(
        self,
        condition: PolicyCondition,
        horizon: int,
        sample_count: int,
        num_steps: int = 8,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, FlowActionInfo]:
        batch_size = condition.current_state.shape[0]
        device = condition.current_state.device
        if horizon <= 0:
            raise ValueError("horizon must be positive.")
        if num_steps <= 0:
            raise ValueError("num_steps must be positive.")

        action_chunk = self.sample_action_chunk(
            condition=condition,
            horizon=horizon,
            num_steps=num_steps,
            deterministic=deterministic,
        )
        t = torch.rand(batch_size, sample_count, 1, device=device)
        eps = torch.randn(batch_size, sample_count, horizon, self.act_dim, device=device)
        initial_flow_loss = self.compute_flow_matching_loss(
            condition=condition,
            target_actions=action_chunk,
            eps=eps,
            t=t,
            reduce_samples=False,
        )
        return action_chunk, FlowActionInfo(loss_eps=eps, loss_t=t, initial_flow_loss=initial_flow_loss)

    @torch.no_grad()
    def sample_action_chunk(
        self,
        condition: PolicyCondition,
        horizon: int,
        num_steps: int = 8,
        deterministic: bool = False,
    ) -> torch.Tensor:
        batch_size = condition.current_state.shape[0]
        device = condition.current_state.device
        if horizon <= 0:
            raise ValueError("horizon must be positive.")
        if num_steps <= 0:
            raise ValueError("num_steps must be positive.")

        noisy_actions = torch.zeros(batch_size, horizon, self.act_dim, device=device)
        if not deterministic:
            noisy_actions = torch.randn_like(noisy_actions)

        time_steps = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
        for step in range(num_steps):
            t_cur = time_steps[step]
            t_next = time_steps[step + 1]
            t = torch.full((batch_size,), t_cur, device=device)
            pred_velocity = self(condition=condition, noisy_actions=noisy_actions, t=t)
            noisy_actions = noisy_actions - (t_cur - t_next) * pred_velocity
        return noisy_actions

    @torch.no_grad()
    def sample_action_chunk_from_noise(
        self,
        condition: PolicyCondition,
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
            pred_velocity = self(condition=condition, noisy_actions=noisy_actions, t=t)
            noisy_actions = noisy_actions - (t_cur - t_next) * pred_velocity
        return noisy_actions


class CrossAttnAdaLNBlock(nn.Module):
    """AdaLN self-attention (bidirectional) -> cross-attention -> FFN.

    Reserved for future policy-only conditioning signals independent of the world
    model/dynamics (e.g. CARLA waypoint sequences, language instructions).
    Structurally mirrors AdaLNBlock (dipawm/models/dynamics/meanflow.py) — same
    zero-init/gating stability pattern, same non-modulated norm2 on the cross-attn
    query side — but self-attention is bidirectional (the action chunk is generated
    and executed jointly, not step-by-step; see SelfAttnAdaLNBlock) and
    cross-attention targets external conditioning tokens instead of future actions.
    """

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True, dropout=dropout)

        self.norm2 = nn.LayerNorm(hidden_dim)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True, dropout=dropout)

        self.norm3 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)
        self.ada_mod = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 7 * hidden_dim))
        # Zero-init: all gates start at 0 → every residual branch contributes nothing at init,
        # matching AdaLNBlock's stability pattern.
        nn.init.zeros_(self.ada_mod[-1].weight)
        nn.init.zeros_(self.ada_mod[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        conditioning_tokens: torch.Tensor,
        conditioning_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shift_sa, scale_sa, gate_sa, gate_ca, shift_mlp, scale_mlp, gate_mlp = self.ada_mod(cond).chunk(7, dim=-1)

        self_in = modulate(self.norm1(x), shift_sa, scale_sa)
        self_out, _ = self.self_attn(self_in, self_in, self_in, need_weights=False)
        x = x + gate_sa.unsqueeze(1) * self.dropout(self_out)

        cross_out, _ = self.cross_attn(
            self.norm2(x),
            conditioning_tokens,
            conditioning_tokens,
            key_padding_mask=conditioning_key_padding_mask,
            need_weights=False,
        )
        x = x + gate_ca.unsqueeze(1) * self.dropout(cross_out)

        x = x + gate_mlp.unsqueeze(1) * self.dropout(self.mlp(modulate(self.norm3(x), shift_mlp, scale_mlp)))
        return x


class DiffusionPolicyCrossAttn(nn.Module):
    """Action-chunk flow-matching policy with an added cross-attention branch.

    Reserved for future policy-only conditioning inputs independent of the world
    model/dynamics — e.g. CARLA waypoint sequences for navigation, or language
    instructions for robotic tasks. Context/current-state conditioning mirrors
    DiffusionPolicy (pooled context + current state as self-attended prefix
    tokens); conditioning_tokens is a required, separate cross-attention input
    since it represents a policy-only signal that doesn't belong in
    PolicyCondition (shared with the world model/dynamics adapter).

    Not wired into any training loop yet — no conditioning data source exists in
    this repo. Exists as scaffolding until one does.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 512,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim

        self.h_proj = nn.Linear(hidden_dim, hidden_dim)
        self.current_state_proj = nn.Linear(obs_dim, hidden_dim)
        self.noisy_action_proj = nn.Linear(act_dim, hidden_dim)
        self.action_pos_embed = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.t_embedder = TimestepEmbedder(hidden_dim)
        self.blocks = nn.ModuleList(
            [
                CrossAttnAdaLNBlock(hidden_dim=hidden_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.output_head = nn.Linear(hidden_dim, act_dim)
        nn.init.zeros_(self.output_head.weight)
        nn.init.zeros_(self.output_head.bias)

    def forward(
        self,
        condition: PolicyCondition,
        noisy_actions: torch.Tensor,
        t: torch.Tensor,
        conditioning_tokens: torch.Tensor,
        conditioning_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_token = self.h_proj(condition.context.pooled).unsqueeze(1)
        state_token = self.current_state_proj(condition.current_state).unsqueeze(1)
        action_tokens = self.noisy_action_proj(noisy_actions) + self.action_pos_embed

        x = torch.cat([h_token, state_token, action_tokens], dim=1)
        cond = self.t_embedder(t)
        conditioning_key_padding_mask = None
        if conditioning_mask is not None:
            conditioning_key_padding_mask = ~conditioning_mask.bool()

        for block in self.blocks:
            x = block(
                x=x,
                cond=cond,
                conditioning_tokens=conditioning_tokens,
                conditioning_key_padding_mask=conditioning_key_padding_mask,
            )

        return self.output_head(x[:, 2:, :])

    def compute_flow_matching_loss(
        self,
        condition: PolicyCondition,
        target_actions: torch.Tensor,
        eps: torch.Tensor,
        t: torch.Tensor,
        conditioning_tokens: torch.Tensor,
        conditioning_mask: torch.Tensor | None = None,
        reduce_samples: bool = False,
    ) -> torch.Tensor:
        if eps.ndim != 4:
            raise ValueError("eps must have shape [B, S, K, act_dim].")
        if t.ndim != 3:
            raise ValueError("t must have shape [B, S, 1].")

        batch_size, sample_count, horizon, act_dim = eps.shape
        if target_actions.shape != (batch_size, horizon, act_dim):
            raise ValueError("target_actions shape must match [B, K, act_dim].")

        expanded_actions = target_actions.unsqueeze(1).expand(batch_size, sample_count, horizon, act_dim)
        noisy_actions = (1.0 - t.unsqueeze(-1)) * expanded_actions + t.unsqueeze(-1) * eps
        target_velocity = eps - expanded_actions

        expanded_condition = PolicyCondition(
            context=_expand_context_encoding(condition.context, sample_count),
            current_state=condition.current_state.unsqueeze(1)
            .expand(batch_size, sample_count, condition.current_state.shape[-1])
            .reshape(batch_size * sample_count, -1),
        )
        expanded_conditioning_tokens = _expand_along_sample_dim(conditioning_tokens, sample_count)
        expanded_conditioning_mask = (
            _expand_along_sample_dim(conditioning_mask, sample_count) if conditioning_mask is not None else None
        )
        pred_velocity = self(
            expanded_condition,
            noisy_actions=noisy_actions.reshape(batch_size * sample_count, horizon, act_dim),
            t=t.reshape(batch_size * sample_count),
            conditioning_tokens=expanded_conditioning_tokens,
            conditioning_mask=expanded_conditioning_mask,
        )
        loss = ((pred_velocity - target_velocity.reshape(batch_size * sample_count, horizon, act_dim)) ** 2).mean(dim=(-1, -2))
        loss = loss.reshape(batch_size, sample_count)
        return loss.mean(dim=-1) if reduce_samples else loss

    @torch.no_grad()
    def sample_action_chunk_with_info(
        self,
        condition: PolicyCondition,
        horizon: int,
        sample_count: int,
        conditioning_tokens: torch.Tensor,
        conditioning_mask: torch.Tensor | None = None,
        num_steps: int = 8,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, FlowActionInfo]:
        batch_size = condition.current_state.shape[0]
        device = condition.current_state.device
        if horizon <= 0:
            raise ValueError("horizon must be positive.")
        if num_steps <= 0:
            raise ValueError("num_steps must be positive.")

        action_chunk = self.sample_action_chunk(
            condition=condition,
            horizon=horizon,
            conditioning_tokens=conditioning_tokens,
            conditioning_mask=conditioning_mask,
            num_steps=num_steps,
            deterministic=deterministic,
        )
        t = torch.rand(batch_size, sample_count, 1, device=device)
        eps = torch.randn(batch_size, sample_count, horizon, self.act_dim, device=device)
        initial_flow_loss = self.compute_flow_matching_loss(
            condition=condition,
            target_actions=action_chunk,
            eps=eps,
            t=t,
            conditioning_tokens=conditioning_tokens,
            conditioning_mask=conditioning_mask,
            reduce_samples=False,
        )
        return action_chunk, FlowActionInfo(loss_eps=eps, loss_t=t, initial_flow_loss=initial_flow_loss)

    @torch.no_grad()
    def sample_action_chunk(
        self,
        condition: PolicyCondition,
        horizon: int,
        conditioning_tokens: torch.Tensor,
        conditioning_mask: torch.Tensor | None = None,
        num_steps: int = 8,
        deterministic: bool = False,
    ) -> torch.Tensor:
        batch_size = condition.current_state.shape[0]
        device = condition.current_state.device
        if horizon <= 0:
            raise ValueError("horizon must be positive.")
        if num_steps <= 0:
            raise ValueError("num_steps must be positive.")

        noisy_actions = torch.zeros(batch_size, horizon, self.act_dim, device=device)
        if not deterministic:
            noisy_actions = torch.randn_like(noisy_actions)

        time_steps = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
        for step in range(num_steps):
            t_cur = time_steps[step]
            t_next = time_steps[step + 1]
            t = torch.full((batch_size,), t_cur, device=device)
            pred_velocity = self(
                condition=condition,
                noisy_actions=noisy_actions,
                t=t,
                conditioning_tokens=conditioning_tokens,
                conditioning_mask=conditioning_mask,
            )
            noisy_actions = noisy_actions - (t_cur - t_next) * pred_velocity
        return noisy_actions

    @torch.no_grad()
    def sample_action_chunk_from_noise(
        self,
        condition: PolicyCondition,
        initial_noise: torch.Tensor,
        conditioning_tokens: torch.Tensor,
        conditioning_mask: torch.Tensor | None = None,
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
            pred_velocity = self(
                condition=condition,
                noisy_actions=noisy_actions,
                t=t,
                conditioning_tokens=conditioning_tokens,
                conditioning_mask=conditioning_mask,
            )
            noisy_actions = noisy_actions - (t_cur - t_next) * pred_velocity
        return noisy_actions


def _expand_along_sample_dim(tensor: torch.Tensor, sample_count: int) -> torch.Tensor:
    batch_size, *rest = tensor.shape
    expanded = tensor.unsqueeze(1).expand(batch_size, sample_count, *rest)
    return expanded.reshape(batch_size * sample_count, *rest)


def _expand_context_encoding(context: ContextEncoding, sample_count: int) -> ContextEncoding:
    batch_size, token_count, hidden_dim = context.tokens.shape
    tokens = (
        context.tokens.unsqueeze(1)
        .expand(batch_size, sample_count, token_count, hidden_dim)
        .reshape(batch_size * sample_count, token_count, hidden_dim)
    )
    pooled = None
    if context.pooled is not None:
        pooled = (
            context.pooled.unsqueeze(1)
            .expand(batch_size, sample_count, hidden_dim)
            .reshape(batch_size * sample_count, hidden_dim)
        )
    token_mask = None
    if context.token_mask is not None:
        token_mask = (
            context.token_mask.unsqueeze(1)
            .expand(batch_size, sample_count, token_count)
            .reshape(batch_size * sample_count, token_count)
        )
    return ContextEncoding(tokens=tokens, pooled=pooled, token_mask=token_mask)
