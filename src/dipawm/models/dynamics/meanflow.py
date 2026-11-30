from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from dipawm.data.schemas import ContextEncoding, WorldModelPrediction
from dipawm.symlog import SymLogTwoHotLoss


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """Scalar timestep embedder adapted from the MeanFlow reference implementation."""

    def __init__(self, hidden_dim: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    @staticmethod
    def positional_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.positional_embedding(t, self.frequency_embedding_size).to(t.dtype))


class AdaLNBlock(nn.Module):
    """
    Adapter block: AdaLN self-attention over [h_t, states] → cross-attention to actions → FFN.

    AdaLN conditions on the MeanFlow timestep (t, r).
    Cross-attention lets prediction tokens query future action tokens.
    """

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        # AdaLN self-attention
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True, dropout=dropout)
        self.ada_mod = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 7 * hidden_dim))

        # Pre-norm cross-attention to action tokens
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True, dropout=dropout)

        # Pre-norm FFN
        self.norm3 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)
        # Zero-init: all gates start at 0 → every residual branch contributes nothing at init.
        # cross_attn out_proj no longer needs zero-init: gate_ca=0 already ensures identity start.
        nn.init.zeros_(self.ada_mod[-1].weight)
        nn.init.zeros_(self.ada_mod[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        action_tokens: torch.Tensor,
        action_key_padding_mask: torch.Tensor | None = None,
        cross_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shift_sa, scale_sa, gate_sa, gate_ca, shift_mlp, scale_mlp, gate_mlp = self.ada_mod(cond).chunk(7, dim=-1)

        normed = modulate(self.norm1(x), shift_sa, scale_sa)
        B, T, D = normed.shape
        Nh = self.self_attn.num_heads
        qkv = F.linear(normed, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, Nh, D // Nh).transpose(1, 2)
        k = k.view(B, T, Nh, D // Nh).transpose(1, 2)
        v = v.view(B, T, Nh, D // Nh).transpose(1, 2)
        sa = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                            dropout_p=self.self_attn.dropout if self.training else 0.0)
        self_out = F.linear(sa.transpose(1, 2).reshape(B, T, D),
                            self.self_attn.out_proj.weight, self.self_attn.out_proj.bias)
        x = x + gate_sa.unsqueeze(1) * self.dropout(self_out)

        Tk = action_tokens.shape[1]
        W_c, b_c = self.cross_attn.in_proj_weight, self.cross_attn.in_proj_bias
        q_c = F.linear(self.norm2(x), W_c[:D], b_c[:D]).view(B, T, Nh, D // Nh).transpose(1, 2)
        k_c = F.linear(action_tokens, W_c[D:2*D], b_c[D:2*D]).view(B, Tk, Nh, D // Nh).transpose(1, 2)
        v_c = F.linear(action_tokens, W_c[2*D:], b_c[2*D:]).view(B, Tk, Nh, D // Nh).transpose(1, 2)
        ca_mask: torch.Tensor | None = None
        if cross_attn_mask is not None:
            ca_mask = cross_attn_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, T, Tk]
        if action_key_padding_mask is not None:
            pad_bias = torch.zeros(B, 1, 1, Tk, dtype=x.dtype, device=x.device)
            pad_bias.masked_fill_(action_key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
            ca_mask = pad_bias if ca_mask is None else ca_mask + pad_bias
        cross_out_c = F.scaled_dot_product_attention(q_c, k_c, v_c, attn_mask=ca_mask,
                                                     dropout_p=self.cross_attn.dropout if self.training else 0.0)
        cross_out = F.linear(cross_out_c.transpose(1, 2).reshape(B, T, D),
                             self.cross_attn.out_proj.weight, self.cross_attn.out_proj.bias)
        x = x + gate_ca.unsqueeze(1) * self.dropout(cross_out)

        x = x + gate_mlp.unsqueeze(1) * self.dropout(self.ffn(modulate(self.norm3(x), shift_mlp, scale_mlp)))
        return x


class MeanFlowDynamicsAdapter(nn.Module):
    """
    MeanFlow dynamics adapter.

    h_t (context.pooled) is prepended as a prefix token so prediction tokens attend
    to compressed history via self-attention. Future actions condition each prediction
    step via cross-attention. AdaLN handles the MeanFlow timestep (t, r).

    Three heads share the final hidden state:
      state_head:         velocity prediction       (flow loss)
      reward_head:        reward — scalar or two-hot (see num_reward_bins)
      continuation_head:  episode continuation      (BCE)

    When num_reward_bins > 1 the reward_head outputs num_reward_bins logits over the
    bins of SymLogTwoHotLoss (symexp-spaced in natural reward space).  pred_rewards
    is the mean reward under that distribution (SymLogTwoHotLoss.decode);
    pred_reward_logits carries the raw logits for the two-hot cross-entropy loss.
    When num_reward_bins == 1 the head is a scalar and pred_reward_logits is None
    (scalar symlog-MSE loss).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 512,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        timestep_embed_dim: int = 256,
        prediction_horizon: int = 16,
        num_reward_bins: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.num_reward_bins = num_reward_bins

        self.h_proj = nn.Linear(hidden_dim, hidden_dim)
        self.noisy_state_proj = nn.Linear(obs_dim, hidden_dim)
        self.action_proj = nn.Linear(act_dim, hidden_dim)
        # Shared learned positional embeddings for future state and action tokens (positions 0..H-1).
        # h_token is a context prefix and carries no step position.
        self.pos_embedding = nn.Embedding(prediction_horizon, hidden_dim)
        self.t_embedder = TimestepEmbedder(hidden_dim, frequency_embedding_size=timestep_embed_dim)
        self.r_embedder = TimestepEmbedder(hidden_dim, frequency_embedding_size=timestep_embed_dim)
        self.blocks = nn.ModuleList([
            AdaLNBlock(hidden_dim=hidden_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(depth)
        ])
        self.norm_final = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.state_head = nn.Linear(hidden_dim, obs_dim)
        self.reward_head = nn.Linear(hidden_dim, max(1, num_reward_bins))
        self.continuation_head = nn.Linear(hidden_dim, 1)

        self._two_hot = SymLogTwoHotLoss(num_reward_bins) if num_reward_bins > 1 else None
        nn.init.zeros_(self.state_head.weight)
        nn.init.zeros_(self.state_head.bias)
        nn.init.zeros_(self.reward_head.weight)
        nn.init.zeros_(self.reward_head.bias)
        nn.init.zeros_(self.continuation_head.weight)
        nn.init.zeros_(self.continuation_head.bias)

    def forward(
        self,
        context: ContextEncoding,
        noisy_future_states: torch.Tensor,
        future_actions: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        future_action_mask: torch.Tensor | None = None,
    ) -> WorldModelPrediction:
        B, H, _ = noisy_future_states.shape

        h_token = self.h_proj(context.pooled).unsqueeze(1)        # [B, 1, hidden_dim]

        positions = torch.arange(H, device=noisy_future_states.device)
        pos_emb = self.pos_embedding(positions)                    # [H, hidden_dim]

        state_tokens = self.noisy_state_proj(noisy_future_states) + pos_emb  # [B, H, hidden_dim]
        action_tokens = self.action_proj(future_actions) + pos_emb           # [B, H, hidden_dim]

        if future_action_mask is not None:
            state_tokens = state_tokens * future_action_mask.unsqueeze(-1).float()

        x = torch.cat([h_token, state_tokens], dim=1)              # [B, H+1, hidden_dim]
        cond = self.t_embedder(t) + self.r_embedder(t - r)         # [B, hidden_dim]
        cross_attn_mask = _causal_cross_mask(H + 1, H, x.device)

        action_key_padding_mask = None
        if future_action_mask is not None:
            action_key_padding_mask = ~future_action_mask.bool()

        for block in self.blocks:
            x = block(
                x=x,
                cond=cond,
                action_tokens=action_tokens,
                action_key_padding_mask=action_key_padding_mask,
                cross_attn_mask=cross_attn_mask,
            )

        hidden = self.norm_final(x[:, 1:, :])  # [B, H, hidden_dim] — discard h_t output at position 0

        raw_reward = self.reward_head(hidden)  # [B, H, num_reward_bins] or [B, H, 1]
        if self._two_hot is not None:
            pred_rewards = self._two_hot.decode(raw_reward)
            pred_reward_logits = raw_reward
        else:
            pred_rewards = raw_reward
            pred_reward_logits = None

        return WorldModelPrediction(
            pred_state_deltas=self.state_head(hidden),
            pred_rewards=pred_rewards,
            pred_continuation_logits=self.continuation_head(hidden),
            pred_reward_logits=pred_reward_logits,
        )


def _causal_cross_mask(n_queries: int, n_keys: int, device: torch.device) -> torch.Tensor:
    """Causal mask for cross-attention: query[i] may attend to key[j] only if j < i.

    h_token is query 0 and attends to no action. state_token[k] is query k+1
    and attends to action_token[0..k], matching the single-step inference case
    where only the current action is available.
    """
    row = torch.arange(n_queries, device=device).unsqueeze(1)  # (n_queries, 1)
    col = torch.arange(n_keys, device=device).unsqueeze(0)     # (1, n_keys)
    mask = torch.full((n_queries, n_keys), float("-inf"), device=device)
    mask[row > col] = 0.0
    return mask
