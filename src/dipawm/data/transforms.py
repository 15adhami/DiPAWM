from __future__ import annotations

import torch

from .normalization import Normalization
from .schemas import DiffusionPretrainBatch, RealReplayWindow, WorldModelBatch

Tensor = torch.Tensor


def replay_window_to_world_model_batch(
    window: RealReplayWindow,
    normalization: Normalization | None = None,
) -> WorldModelBatch:
    history_states = window.history_states
    current_state = window.current_state
    future_states = window.future_states
    target_state_deltas = future_states - current_state.unsqueeze(1)
    target_rewards = window.future_rewards

    if normalization is not None:
        history_states = normalization.normalize_obs(history_states)
        current_state = normalization.normalize_obs(current_state)
        target_state_deltas = normalization.normalize_delta(target_state_deltas)

    target_continuation = 1.0 - window.future_dones.to(dtype=history_states.dtype)

    return WorldModelBatch(
        history_states=history_states,
        history_actions=window.history_actions,
        history_state_mask=window.history_state_mask,
        history_action_mask=window.history_action_mask,
        future_actions=window.future_actions,
        future_action_mask=window.future_mask,
        future_target_mask=window.future_mask,
        target_state_deltas=target_state_deltas,
        target_rewards=target_rewards,
        target_continuation=target_continuation,
        current_state=current_state,
    )


def replay_window_to_diffusion_pretrain_batch(
    window: RealReplayWindow,
    normalization: Normalization | None = None,
) -> DiffusionPretrainBatch:
    history_states = window.history_states
    current_state = window.current_state

    if normalization is not None:
        history_states = normalization.normalize_obs(history_states)
        current_state = normalization.normalize_obs(current_state)

    return DiffusionPretrainBatch(
        history_states=history_states,
        history_actions=window.history_actions,
        history_state_mask=window.history_state_mask,
        history_action_mask=window.history_action_mask,
        current_state=current_state,
        target_action_chunk=window.future_actions,
        action_chunk_mask=window.future_mask,
    )
