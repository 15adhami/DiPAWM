from __future__ import annotations

from collections.abc import Sequence

import torch

from dipawm.data.normalization import Normalization
from dipawm.data.schemas import ContextEncoding, ImaginationRolloutBatch, PolicyCondition
from dipawm.models.context import ContextEncoder
from dipawm.models.dynamics import MeanFlowDynamicsAdapter
from dipawm.models.policy import GaussianPolicy


@torch.no_grad()
def sample_meanflow_transitions(
    dynamics_adapter: MeanFlowDynamicsAdapter,
    context: ContextEncoding,
    future_actions: torch.Tensor,
    future_action_mask: torch.Tensor,
    schedule: Sequence[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample future state transitions using the MeanFlow dynamics adapter.

    schedule: monotonically decreasing time steps from 1.0 to 0.0, e.g.
      [1.0, 0.0]          — K=1, single step (fastest)
      [1.0, 0.5, 0.0]    — K=2, equal steps
      [1.0, 0.25, 0.0]   — K=2, front-loaded (cleaner reward/terminal signal)
      [1.0, 0.75, 0.5, 0.25, 0.0] — K=4, full schedule
    """
    batch_size, horizon, _ = future_actions.shape
    device = future_actions.device
    z_states = torch.randn(batch_size, horizon, dynamics_adapter.obs_dim, device=device)
    final_logits = None
    pred_rewards = None

    for i in range(len(schedule) - 1):
        t_cur  = schedule[i]
        t_next = schedule[i + 1]
        t = torch.full((batch_size,), t_cur,  device=device)
        r = torch.full((batch_size,), t_next, device=device)
        prediction = dynamics_adapter(
            context=context,
            noisy_future_states=z_states,
            future_actions=future_actions,
            r=r,
            t=t,
            future_action_mask=future_action_mask,
        )
        z_states = z_states - (t_cur - t_next) * prediction.pred_state_deltas
        pred_rewards = prediction.pred_rewards
        final_logits = prediction.pred_continuation_logits

    if final_logits is None or pred_rewards is None:
        raise RuntimeError("MeanFlow sampler did not produce continuation logits.")
    return torch.cat([z_states, pred_rewards], dim=-1), final_logits


@torch.no_grad()
def imagine_rollout(
    context_encoder: ContextEncoder,
    dynamics_adapter: MeanFlowDynamicsAdapter,
    gaussian_policy: GaussianPolicy,
    normalization: Normalization,
    history_states: torch.Tensor,
    history_actions: torch.Tensor,
    history_action_mask: torch.Tensor,
    rollout_horizon: int,
    sampling_schedule: Sequence[float] = (1.0, 0.0),
    deterministic_policy: bool = False,
) -> ImaginationRolloutBatch:
    """Roll out the world model for rollout_horizon steps.

    Each step slides the history window with update_history_window and re-encodes
    it with the same context-encoder forward pass used in training.
    """
    context = context_encoder(
        normalization.normalize_obs(history_states),
        history_actions,
        history_action_mask=history_action_mask,
    )

    current_state = history_states[:, -1]
    norm_current = normalization.normalize_obs(current_state)
    batch_size = history_states.shape[0]
    device = history_states.device

    batches: list[ImaginationRolloutBatch] = []

    def _compact(ctx: ContextEncoding) -> ContextEncoding:
        """Strip full token sequence — downstream only uses pooled."""
        return ContextEncoding(tokens=ctx.pooled.unsqueeze(1), pooled=ctx.pooled, token_mask=None)

    for _ in range(rollout_horizon):
        condition = PolicyCondition(context=context, current_state=norm_current)
        sampled_action, raw_action, log_prob, entropy = gaussian_policy.sample(
            condition, deterministic=deterministic_policy
        )

        # Single future step (horizon=1 avoids unused computation in the adapter).
        future_actions = sampled_action.unsqueeze(1)          # [B, 1, act_dim]
        future_action_mask = torch.ones(batch_size, 1, device=device, dtype=torch.bool)

        sampled_transition, continuation_logits = sample_meanflow_transitions(
            dynamics_adapter=dynamics_adapter,
            context=context,
            future_actions=future_actions,
            future_action_mask=future_action_mask,
            schedule=sampling_schedule,
        )

        first_transition = sampled_transition[:, 0]
        predicted_delta  = normalization.denormalize_delta(first_transition[:, :-1])
        predicted_reward = first_transition[:, -1:]
        next_state       = current_state + predicted_delta
        continuation     = torch.sigmoid(continuation_logits[:, 0])

        history_states, history_actions, history_action_mask = update_history_window(
            history_states=history_states,
            history_actions=history_actions,
            history_action_mask=history_action_mask,
            action=sampled_action,
            next_state=next_state,
        )
        next_context = context_encoder(
            normalization.normalize_obs(history_states),
            history_actions,
            history_action_mask=history_action_mask,
        )

        batches.append(ImaginationRolloutBatch(
            current_state=current_state,
            proposed_actions=sampled_action,
            raw_proposed_actions=raw_action,
            rewards=predicted_reward,
            next_states=next_state,
            continuation=continuation,
            context=_compact(context),
            next_context=_compact(next_context),
            log_probs=log_prob,
            entropies=entropy,
        ))

        context       = next_context
        current_state = next_state
        norm_current  = normalization.normalize_obs(next_state)

    return _merge_rollout_batches(batches)


def update_history_window(
    history_states: torch.Tensor,
    history_actions: torch.Tensor,
    history_action_mask: torch.Tensor,
    action: torch.Tensor,
    next_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slide the window one step: record `action` as taken from the current last
    state and append `next_state`. Padding slots stay marked as padding."""
    next_history_states = torch.cat([history_states[:, 1:], next_state.unsqueeze(1)], dim=1)
    next_history_actions = torch.zeros_like(history_actions)
    next_history_action_mask = torch.zeros_like(history_action_mask)
    if history_actions.shape[1] > 1:
        next_history_actions[:, :-2] = history_actions[:, 1:-1]
        next_history_action_mask[:, :-2] = history_action_mask[:, 1:-1]
    next_history_actions[:, -2] = action
    next_history_action_mask[:, -2] = True
    return next_history_states, next_history_actions, next_history_action_mask


def _merge_rollout_batches(batches: list[ImaginationRolloutBatch]) -> ImaginationRolloutBatch:
    if not batches:
        raise ValueError("Cannot merge an empty rollout sequence.")

    def cat_tensor(name: str) -> torch.Tensor | None:
        values = [getattr(batch, name) for batch in batches]
        if values[0] is None:
            return None
        return torch.cat(values, dim=0)

    def cat_context(name: str) -> ContextEncoding | None:
        values = [getattr(batch, name) for batch in batches]
        return None if values[0] is None else ContextEncoding.cat(values)

    return ImaginationRolloutBatch(
        current_state=cat_tensor("current_state"),
        proposed_actions=cat_tensor("proposed_actions"),
        raw_proposed_actions=cat_tensor("raw_proposed_actions"),
        rewards=cat_tensor("rewards"),
        next_states=cat_tensor("next_states"),
        continuation=cat_tensor("continuation"),
        context=cat_context("context"),
        next_context=cat_context("next_context"),
        log_probs=cat_tensor("log_probs"),
        entropies=cat_tensor("entropies"),
        advantages=cat_tensor("advantages"),
        value_targets=cat_tensor("value_targets"),
    )
