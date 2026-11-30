from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from dipawm.data.history import state_mask_from_action_mask
from dipawm.data.schemas import ContextEncoding

Tensor = torch.Tensor


def _split_heads(x: Tensor, num_heads: int) -> Tensor:
    B, L, D = x.shape
    return x.view(B, L, num_heads, D // num_heads).transpose(1, 2)  # [B, H, L, d]


def _merge_heads(x: Tensor) -> Tensor:
    B, H, L, d = x.shape
    return x.transpose(1, 2).contiguous().view(B, L, H * d)


def _rotate_half(x: Tensor) -> Tensor:
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x: [B, num_heads, L, head_dim]; cos/sin: [1, 1, L, head_dim]."""
    return x * cos + _rotate_half(x) * sin


class RoPEEmbedding(nn.Module):
    """Rotary Position Embedding.

    Encodes position as a rotation applied to Q and K at attention time, so
    the attention score depends only on the relative distance between positions.
    """

    def __init__(self, head_dim: int, base: int = 10000) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        """positions: [L] integer → (cos, sin) each of shape [1, 1, L, head_dim]."""
        freqs = torch.outer(positions.float(), self.inv_freq)   # [L, head_dim/2]
        emb = torch.cat([freqs, freqs], dim=-1)                 # [L, head_dim]
        cos = emb.cos().unsqueeze(0).unsqueeze(0)               # [1, 1, L, head_dim]
        sin = emb.sin().unsqueeze(0).unsqueeze(0)
        return cos, sin


class _ContextBlock(nn.Module):
    """Causal self-attention over state tokens + cross-attention to action tokens + FFN.

    Position is encoded via RoPE applied to Q and K; V carries no position signal.
    """

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.num_heads = num_heads

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.sa_q = nn.Linear(hidden_dim, hidden_dim)
        self.sa_k = nn.Linear(hidden_dim, hidden_dim)
        self.sa_v = nn.Linear(hidden_dim, hidden_dim)
        self.sa_out = nn.Linear(hidden_dim, hidden_dim)

        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ca_q = nn.Linear(hidden_dim, hidden_dim)
        self.ca_k = nn.Linear(hidden_dim, hidden_dim)
        self.ca_v = nn.Linear(hidden_dim, hidden_dim)
        self.ca_out = nn.Linear(hidden_dim, hidden_dim)

        self.norm3 = nn.LayerNorm(hidden_dim)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        state_tokens: Tensor,
        action_tokens: Tensor,
        self_attn_mask: Tensor,
        key_padding_mask: Tensor | None,
        rope_cos: Tensor,
        rope_sin: Tensor,
    ) -> Tensor:
        """Returns the updated state tokens [B, L, D].

        self_attn_mask: [B, 1, L, L] bool — True where a query may attend to a key.
        rope_cos, rope_sin: [1, 1, L, head_dim] — applied to Q and K in both
        self-attention (state positions) and cross-attention (shared positions).
        """
        dropout_p = self.dropout.p if self.training else 0.0

        # Causal self-attention with RoPE
        normed = self.norm1(state_tokens)
        Q  = _apply_rope(_split_heads(self.sa_q(normed), self.num_heads), rope_cos, rope_sin)
        K  = _apply_rope(_split_heads(self.sa_k(normed), self.num_heads), rope_cos, rope_sin)
        V  = _split_heads(self.sa_v(normed), self.num_heads)
        sa_out = F.scaled_dot_product_attention(Q, K, V, attn_mask=self_attn_mask, dropout_p=dropout_p)
        state_tokens = state_tokens + self.dropout(self.sa_out(_merge_heads(sa_out)))

        # Cross-attention: state tokens query action tokens (both share the same positions)
        normed2 = self.norm2(state_tokens)
        Q_ca  = _apply_rope(_split_heads(self.ca_q(normed2),       self.num_heads), rope_cos, rope_sin)
        K_ca  = _apply_rope(_split_heads(self.ca_k(action_tokens), self.num_heads), rope_cos, rope_sin)
        V_ca  = _split_heads(self.ca_v(action_tokens), self.num_heads)
        if key_padding_mask is not None:
            # key_padding_mask [B, L]: True = ignore that key position
            B, L_kv = key_padding_mask.shape
            L_q = normed2.shape[1]
            attn_bias = key_padding_mask.unsqueeze(1).unsqueeze(2).expand(B, 1, L_q, L_kv)
            attn_bias = attn_bias.float().masked_fill(attn_bias.bool(), float("-inf"))
            ca_out = F.scaled_dot_product_attention(Q_ca, K_ca, V_ca, attn_mask=attn_bias, dropout_p=dropout_p)
        else:
            ca_out = F.scaled_dot_product_attention(Q_ca, K_ca, V_ca, dropout_p=dropout_p)
        state_tokens = state_tokens + self.dropout(self.ca_out(_merge_heads(ca_out)))

        state_tokens = state_tokens + self.dropout(self.ffn(self.norm3(state_tokens)))
        return state_tokens


class ContextEncoder(nn.Module):
    """Causal state/action history encoder.

    Training, acting and imagination all encode a history window through the
    same forward() pass.  Position is encoded via RoPE (Rotary Position
    Embedding) applied to Q and K at attention time.

    Windows follow dipawm.data.history.  States in slots before the start of the
    episode are ignored; which slots those are follows from the action mask.
    Without an action mask every slot is treated as real.

    pooling_mode:
      "last" — returns tokens[:, -1, :] as pooled (the newest state's
               representation after attending causally to full history).
      "mean" — mean over the tokens of real states, including the newest.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 512,
        depth: int = 4,
        num_heads: int = 8,
        context_length: int = 64,
        mlp_ratio: float = 4.0,
        pooling_mode: str = "last",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if pooling_mode not in ("last", "mean"):
            raise ValueError(f"pooling_mode must be 'last' or 'mean', got {pooling_mode!r}")
        self.pooling_mode = pooling_mode
        self.context_length = context_length
        self.state_proj = nn.Linear(obs_dim, hidden_dim)
        self.action_proj = nn.Linear(act_dim, hidden_dim)
        self.rope = RoPEEmbedding(hidden_dim // num_heads)
        self.blocks = nn.ModuleList([
            _ContextBlock(hidden_dim, num_heads, mlp_ratio, dropout=dropout)
            for _ in range(depth)
        ])
        # Pre-LN blocks leave the residual stream's scale unconstrained across depth;
        # this caps it to a controlled, learned scale before tokens/pooled are handed
        # to downstream consumers (dynamics adapter, policy, critic) — standard practice
        # (GPT-2's ln_f, LLaMA's final RMSNorm) that this encoder was otherwise missing.
        self.final_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        history_states: Tensor,
        history_actions: Tensor,
        history_action_mask: Tensor | None = None,
    ) -> ContextEncoding:
        B, L, _ = history_states.shape
        positions = torch.arange(L, device=history_states.device)
        rope_cos, rope_sin = self.rope(positions)  # [1, 1, L, head_dim]

        state_tokens = self.state_proj(history_states)
        action_tokens = self.action_proj(history_actions)
        if history_action_mask is None:
            state_mask = torch.ones(B, L, dtype=torch.bool, device=history_states.device)
        else:
            state_mask = state_mask_from_action_mask(history_action_mask)
        self_attn_mask = self._make_self_attn_mask(state_mask)
        key_padding_mask = self._make_key_padding_mask(history_action_mask)

        for block in self.blocks:
            state_tokens = block(
                state_tokens, action_tokens, self_attn_mask, key_padding_mask, rope_cos, rope_sin
            )

        state_tokens = self.final_norm(state_tokens)
        pooled = self._pool(state_tokens, state_mask)
        return ContextEncoding(tokens=state_tokens, pooled=pooled, token_mask=state_mask)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_self_attn_mask(self, state_mask: Tensor) -> Tensor:
        """[B, 1, L, L] bool: causal, and only real states are attended to.

        A slot may always attend to itself, so a padding slot never has an empty
        row (which would produce NaN).  No real slot attends to a padding slot.
        """
        L = state_mask.shape[1]
        causal = torch.ones(L, L, dtype=torch.bool, device=state_mask.device).tril()
        itself = torch.eye(L, dtype=torch.bool, device=state_mask.device)
        return (causal & (state_mask.unsqueeze(1) | itself)).unsqueeze(1)

    def _make_key_padding_mask(self, history_action_mask: Tensor | None) -> Tensor | None:
        if history_action_mask is None:
            return None
        key_padding_mask = ~history_action_mask
        all_masked = key_padding_mask.all(dim=-1, keepdim=True)
        if all_masked.any():
            key_padding_mask = key_padding_mask & ~all_masked
        return key_padding_mask

    def _pool(self, state_tokens: Tensor, state_mask: Tensor) -> Tensor:
        if self.pooling_mode == "last":
            return state_tokens[:, -1, :]
        weights = state_mask.unsqueeze(-1).to(state_tokens.dtype)
        return (state_tokens * weights).sum(dim=1) / weights.sum(dim=1)
