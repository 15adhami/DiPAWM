from __future__ import annotations

from collections.abc import Sequence

import torch

from dipawm.data.normalization import Normalization
from dipawm.data.schemas import ContextEncoding, FlowActionInfo, PolicyCondition, Stage2DenseValueBatch, Stage2RolloutBatch
from dipawm.models.context import ContextEncoder
from dipawm.models.dynamics import MeanFlowDynamicsAdapter
from dipawm.models.policy import DiffusionPolicy
from dipawm.rollout.imagination import sample_meanflow_transitions, update_history_window


@torch.no_grad()
def imagine_fpo_rollout(
    context_encoder: ContextEncoder,
    dynamics_adapter: MeanFlowDynamicsAdapter,
    diffusion_policy: DiffusionPolicy,
    normalization: Normalization,
    history_states: torch.Tensor,
    history_actions: torch.Tensor,
    history_action_mask: torch.Tensor,
    macro_steps: int,
    chunk_size: int,
    fpo_samples: int,
    sampling_schedule: Sequence[float] = (1.0, 0.25, 0.0),
    num_policy_flow_steps: int = 8,
    discount: float = 0.99,
    deterministic_policy: bool = False,
) -> tuple[Stage2RolloutBatch, Stage2DenseValueBatch]:
    batches: list[Stage2RolloutBatch] = []
    dense_batches: list[Stage2DenseValueBatch] = []
    cur_history_states = history_states
    cur_history_actions = history_actions
    cur_history_action_mask = history_action_mask

    normalized_history_states = normalization.normalize_obs(cur_history_states)
    context = context_encoder(
        normalized_history_states,
        cur_history_actions,
        history_action_mask=cur_history_action_mask,
    )

    for _ in range(macro_steps):
        current_state = cur_history_states[:, -1]
        normalized_current_state = normalization.normalize_obs(current_state)
        condition = PolicyCondition(context=context, current_state=normalized_current_state)
        action_chunk, action_info = diffusion_policy.sample_action_chunk_with_info(
            condition=condition,
            horizon=chunk_size,
            sample_count=fpo_samples,
            num_steps=num_policy_flow_steps,
            deterministic=deterministic_policy,
        )
        future_action_mask = torch.ones(
            action_chunk.shape[0],
            action_chunk.shape[1],
            device=action_chunk.device,
            dtype=torch.bool,
        )
        sampled_transition, continuation_logits = sample_meanflow_transitions(
            dynamics_adapter=dynamics_adapter,
            context=context,
            future_actions=action_chunk,
            future_action_mask=future_action_mask,
            schedule=sampling_schedule,
        )
        predicted_delta = normalization.denormalize_delta(sampled_transition[:, :, :-1])
        predicted_reward = sampled_transition[:, :, -1:]
        predicted_states = current_state.unsqueeze(1) + predicted_delta
        next_state = predicted_states[:, -1]
        per_step_continuation = torch.sigmoid(continuation_logits)
        aggregated_reward = aggregate_discounted_rewards(
            predicted_reward,
            per_step_continuation,
            discount=discount,
        )
        continuation = aggregate_chunk_continuation(per_step_continuation)

        # Dense per-primitive-step value-training rows, built entirely from tensors
        # already computed above (predicted_states/predicted_reward/per_step_continuation)
        # — no extra network calls. The pre-chunk `context` is reused (not recomputed)
        # across all chunk_size sub-positions, since re-encoding context at every
        # primitive step would require the (deliberately deferred) expensive path.
        dense_current_states = torch.cat([current_state.unsqueeze(1), predicted_states[:, :-1]], dim=1)
        dense_batches.append(
            Stage2DenseValueBatch(
                current_state=dense_current_states.reshape(-1, dense_current_states.shape[-1]),
                next_state=predicted_states.reshape(-1, predicted_states.shape[-1]),
                reward=predicted_reward.reshape(-1, predicted_reward.shape[-1]),
                continuation=per_step_continuation.reshape(-1, per_step_continuation.shape[-1]),
                context=_repeat_interleave_context(context, chunk_size),
            )
        )

        next_history_states, next_history_actions, next_history_action_mask = rollout_history_window_with_chunk(
            history_states=cur_history_states,
            history_actions=cur_history_actions,
            history_action_mask=cur_history_action_mask,
            action_chunk=action_chunk,
            predicted_states=predicted_states,
        )
        normalized_next_history_states = normalization.normalize_obs(next_history_states)
        next_context = context_encoder(
            normalized_next_history_states,
            next_history_actions,
            history_action_mask=next_history_action_mask,
        )

        batches.append(
            Stage2RolloutBatch(
                current_state=current_state,
                next_states=next_state,
                action_chunk=action_chunk,
                rewards=aggregated_reward,
                continuation=continuation,
                context=context,
                next_context=next_context,
                action_info=action_info,
            )
        )

        cur_history_states = next_history_states
        cur_history_actions = next_history_actions
        cur_history_action_mask = next_history_action_mask
        context = next_context

    return merge_stage2_rollouts(batches), Stage2DenseValueBatch.cat(dense_batches)


def _repeat_interleave_context(context: ContextEncoding, repeats: int) -> ContextEncoding:
    return ContextEncoding(
        tokens=context.tokens.repeat_interleave(repeats, dim=0),
        pooled=None if context.pooled is None else context.pooled.repeat_interleave(repeats, dim=0),
        token_mask=None if context.token_mask is None else context.token_mask.repeat_interleave(repeats, dim=0),
    )


def aggregate_discounted_rewards(
    predicted_rewards: torch.Tensor,
    per_step_continuation: torch.Tensor,
    discount: float = 0.99,
) -> torch.Tensor:
    batch_size, horizon, _ = predicted_rewards.shape
    aggregated_reward = torch.zeros(batch_size, 1, device=predicted_rewards.device, dtype=predicted_rewards.dtype)
    survival = torch.ones_like(aggregated_reward)
    for step in range(horizon):
        aggregated_reward = aggregated_reward + (discount**step) * survival * predicted_rewards[:, step]
        survival = survival * per_step_continuation[:, step]
    return aggregated_reward


def aggregate_chunk_continuation(per_step_continuation: torch.Tensor) -> torch.Tensor:
    return per_step_continuation.prod(dim=1)


def rollout_history_window_with_chunk(
    history_states: torch.Tensor,
    history_actions: torch.Tensor,
    history_action_mask: torch.Tensor,
    action_chunk: torch.Tensor,
    predicted_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    next_history_states = history_states
    next_history_actions = history_actions
    next_history_action_mask = history_action_mask
    horizon = action_chunk.shape[1]
    for step in range(horizon):
        next_history_states, next_history_actions, next_history_action_mask = update_history_window(
            history_states=next_history_states,
            history_actions=next_history_actions,
            history_action_mask=next_history_action_mask,
            action=action_chunk[:, step],
            next_state=predicted_states[:, step],
        )
    return next_history_states, next_history_actions, next_history_action_mask


def merge_stage2_rollouts(batches: list[Stage2RolloutBatch]) -> Stage2RolloutBatch:
    if not batches:
        raise ValueError("Cannot merge an empty Stage 2 rollout list.")

    def cat_context(name: str):
        values = [getattr(batch, name) for batch in batches]
        return type(values[0])(
            tokens=torch.cat([value.tokens for value in values], dim=0),
            pooled=None if values[0].pooled is None else torch.cat([value.pooled for value in values], dim=0),
            token_mask=None if values[0].token_mask is None else torch.cat([value.token_mask for value in values], dim=0),
        )

    action_info_values = [batch.action_info for batch in batches]
    merged_action_info = FlowActionInfo(
        loss_eps=torch.cat([value.loss_eps for value in action_info_values], dim=0),
        loss_t=torch.cat([value.loss_t for value in action_info_values], dim=0),
        initial_flow_loss=torch.cat([value.initial_flow_loss for value in action_info_values], dim=0),
    )

    return Stage2RolloutBatch(
        current_state=torch.cat([batch.current_state for batch in batches], dim=0),
        next_states=torch.cat([batch.next_states for batch in batches], dim=0),
        action_chunk=torch.cat([batch.action_chunk for batch in batches], dim=0),
        rewards=torch.cat([batch.rewards for batch in batches], dim=0),
        continuation=torch.cat([batch.continuation for batch in batches], dim=0),
        context=cat_context("context"),
        next_context=cat_context("next_context"),
        action_info=merged_action_info,
    )
