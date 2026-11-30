from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

Tensor = torch.Tensor


@dataclass(slots=True)
class ContextEncoding:
    tokens: Tensor
    pooled: Tensor | None = None
    token_mask: Tensor | None = None

    def __post_init__(self) -> None:
        if self.tokens.ndim != 3:
            raise ValueError("ContextEncoding.tokens must have shape [B, T_ctx, D].")
        if self.pooled is not None and self.pooled.ndim != 2:
            raise ValueError("ContextEncoding.pooled must have shape [B, D].")
        if self.token_mask is not None and self.token_mask.shape[:2] != self.tokens.shape[:2]:
            raise ValueError("ContextEncoding.token_mask must match [B, T_ctx].")

    def detach(self) -> ContextEncoding:
        return ContextEncoding(
            tokens=self.tokens.detach(),
            pooled=self.pooled.detach() if self.pooled is not None else None,
            token_mask=self.token_mask.detach() if self.token_mask is not None else None,
        )

    def __getitem__(self, indices: Tensor | slice) -> ContextEncoding:
        return ContextEncoding(
            tokens=self.tokens[indices],
            pooled=self.pooled[indices] if self.pooled is not None else None,
            token_mask=self.token_mask[indices] if self.token_mask is not None else None,
        )

    @staticmethod
    def cat(encodings: Sequence[ContextEncoding]) -> ContextEncoding:
        return ContextEncoding(
            tokens=torch.cat([e.tokens for e in encodings], dim=0),
            pooled=None if encodings[0].pooled is None else torch.cat([e.pooled for e in encodings], dim=0),
            token_mask=None if encodings[0].token_mask is None else torch.cat([e.token_mask for e in encodings], dim=0),
        )


@dataclass(slots=True)
class RealReplayWindow:
    history_states: Tensor
    history_actions: Tensor
    history_state_mask: Tensor
    history_action_mask: Tensor
    future_states: Tensor
    future_actions: Tensor
    future_rewards: Tensor
    future_dones: Tensor
    future_mask: Tensor
    current_state: Tensor


@dataclass(slots=True)
class WorldModelBatch:
    history_states: Tensor
    history_actions: Tensor
    history_state_mask: Tensor
    history_action_mask: Tensor
    future_actions: Tensor
    future_action_mask: Tensor
    future_target_mask: Tensor
    target_state_deltas: Tensor
    target_rewards: Tensor
    target_continuation: Tensor
    current_state: Tensor


@dataclass(slots=True)
class PolicyCondition:
    context: ContextEncoding
    current_state: Tensor

    def detach(self) -> PolicyCondition:
        return PolicyCondition(
            context=self.context.detach(),
            current_state=self.current_state.detach(),
        )


@dataclass(slots=True)
class DiffusionPretrainBatch:
    history_states: Tensor
    history_actions: Tensor
    history_state_mask: Tensor
    history_action_mask: Tensor
    current_state: Tensor
    target_action_chunk: Tensor
    action_chunk_mask: Tensor


@dataclass(slots=True)
class FlowActionInfo:
    loss_eps: Tensor
    loss_t: Tensor
    initial_flow_loss: Tensor


@dataclass(slots=True)
class DenoisingActionInfo:
    full_x_t_path: Tensor
    initial_log_likelihood: Tensor


@dataclass(slots=True)
class Stage2RolloutBatch:
    current_state: Tensor
    next_states: Tensor
    action_chunk: Tensor
    rewards: Tensor
    continuation: Tensor
    context: ContextEncoding
    next_context: ContextEncoding
    action_info: FlowActionInfo | DenoisingActionInfo
    advantages: Tensor | None = None
    value_targets: Tensor | None = None


@dataclass(slots=True)
class Stage2DenseValueBatch:
    """Per-primitive-step transitions for value-function training.

    Unlike Stage2RolloutBatch (one row per macro-step / action-chunk boundary),
    this holds one row per primitive env step inside every chunk, built from
    the world model's already-computed per-step outputs (predicted_states,
    predicted_reward, per_step_continuation) at zero extra network-call cost.
    Not consumed by FpoLoss — used only for an auxiliary 1-step TD value loss.
    """

    current_state: Tensor
    next_state: Tensor
    reward: Tensor
    continuation: Tensor
    context: ContextEncoding

    @staticmethod
    def cat(batches: Sequence[Stage2DenseValueBatch]) -> Stage2DenseValueBatch:
        return Stage2DenseValueBatch(
            current_state=torch.cat([b.current_state for b in batches], dim=0),
            next_state=torch.cat([b.next_state for b in batches], dim=0),
            reward=torch.cat([b.reward for b in batches], dim=0),
            continuation=torch.cat([b.continuation for b in batches], dim=0),
            context=ContextEncoding.cat([b.context for b in batches]),
        )


@dataclass(slots=True)
class ImaginationRolloutBatch:
    current_state: Tensor
    proposed_actions: Tensor
    rewards: Tensor
    next_states: Tensor
    continuation: Tensor
    context: ContextEncoding | None = None
    next_context: ContextEncoding | None = None
    log_probs: Tensor | None = None
    entropies: Tensor | None = None
    advantages: Tensor | None = None
    value_targets: Tensor | None = None
    # Pre-clip raw Gaussian sample corresponding to proposed_actions.
    # Required for policy gradient recomputation — see GaussianPolicy.sample().
    raw_proposed_actions: Tensor | None = None


@dataclass(slots=True)
class WorldModelPrediction:
    pred_state_deltas: Tensor
    pred_rewards: Tensor            # expected reward in natural space [B, T, 1]
    pred_continuation_logits: Tensor
    pred_reward_logits: Tensor | None = None  # raw two-hot logits [B, T, num_bins]; None when scalar head
