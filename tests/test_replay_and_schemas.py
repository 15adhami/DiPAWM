from __future__ import annotations

import torch

from dipawm.data.replay import EpisodeReplayBuffer
from dipawm.data.schemas import ContextEncoding
from dipawm.data.transforms import (
    replay_window_to_diffusion_pretrain_batch,
    replay_window_to_world_model_batch,
)
from dipawm.models.context import ContextEncoder
from dipawm.models.dynamics import MeanFlowDynamicsAdapter
from dipawm.objectives import MeanFlowWorldModelLoss


def test_context_encoding_validates_token_rank() -> None:
    tokens = torch.randn(2, 8, 512)
    pooled = torch.randn(2, 512)
    encoding = ContextEncoding(tokens=tokens, pooled=pooled)
    assert encoding.tokens.shape == (2, 8, 512)


def test_replay_buffer_samples_aligned_windows() -> None:
    buffer = EpisodeReplayBuffer(context_length=4, prediction_horizon=3)
    states = torch.randn(8, 5)
    actions = torch.randn(7, 2)
    rewards = torch.randn(7)
    dones = torch.zeros(7)
    buffer.add_episode(states=states, actions=actions, rewards=rewards, dones=dones)

    batch = buffer.sample_window(batch_size=2)

    assert batch.history_states.shape == (2, 4, 5)
    assert batch.history_actions.shape == (2, 4, 2)
    assert batch.future_states.shape == (2, 3, 5)
    assert batch.future_actions.shape == (2, 3, 2)
    assert torch.equal(batch.history_action_mask[:, -1], torch.zeros(2, dtype=torch.bool))


def test_replay_window_converts_to_world_model_batch() -> None:
    buffer = EpisodeReplayBuffer(context_length=4, prediction_horizon=3)
    states = torch.arange(40, dtype=torch.float32).view(8, 5)
    actions = torch.randn(7, 2)
    rewards = torch.randn(7)
    dones = torch.zeros(7)
    buffer.add_episode(states=states, actions=actions, rewards=rewards, dones=dones)

    window = buffer.sample_window(batch_size=2)
    batch = replay_window_to_world_model_batch(window)

    assert batch.history_states.shape == (2, 4, 5)
    assert batch.target_state_deltas.shape == (2, 3, 5)
    assert batch.target_rewards.shape == (2, 3, 1)
    assert batch.target_continuation.shape == (2, 3, 1)
    assert torch.equal(batch.future_action_mask, window.future_mask)


def test_replay_window_converts_to_diffusion_pretrain_batch() -> None:
    buffer = EpisodeReplayBuffer(context_length=4, prediction_horizon=3)
    states = torch.randn(8, 5)
    actions = torch.randn(7, 2)
    rewards = torch.randn(7)
    dones = torch.zeros(7)
    buffer.add_episode(states=states, actions=actions, rewards=rewards, dones=dones)

    window = buffer.sample_window(batch_size=2)
    batch = replay_window_to_diffusion_pretrain_batch(window)

    assert batch.history_states.shape == (2, 4, 5)
    assert batch.current_state.shape == (2, 5)
    assert batch.target_action_chunk.shape == (2, 3, 2)
    assert torch.equal(batch.action_chunk_mask, window.future_mask)


def test_meanflow_world_model_loss_produces_scalar_losses() -> None:
    buffer = EpisodeReplayBuffer(context_length=4, prediction_horizon=3)
    states = torch.randn(8, 5)
    actions = torch.randn(7, 2)
    rewards = torch.randn(7)
    dones = torch.zeros(7)
    buffer.add_episode(states=states, actions=actions, rewards=rewards, dones=dones)

    window = buffer.sample_window(batch_size=2)
    batch = replay_window_to_world_model_batch(window)

    context_encoder = ContextEncoder(obs_dim=5, act_dim=2, hidden_dim=32)
    dynamics = MeanFlowDynamicsAdapter(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4)
    objective = MeanFlowWorldModelLoss()

    losses = objective(context_encoder=context_encoder, dynamics_adapter=dynamics, batch=batch)

    assert {"loss", "flow_loss", "reward_loss", "continuation_loss"}.issubset(losses.keys())
    for key in {"loss", "flow_loss", "reward_loss", "continuation_loss"}:
        value = losses[key]
        assert value.ndim == 0
        assert torch.isfinite(value), f"{key} is not finite"


def test_replay_buffer_samples_short_episodes() -> None:
    """Short episodes (< context_length + prediction_horizon - 1) must now be sampled.
    History is left-padded with zeros; partial future windows use future_mask=False for
    the missing steps.  The WM loss already gates on future_target_mask so partial
    windows are safe to include in training."""
    buffer = EpisodeReplayBuffer(context_length=4, prediction_horizon=3)
    # 2-step episode: shorter than both context_length and prediction_horizon
    states = torch.randn(3, 5)
    actions = torch.randn(2, 2)
    rewards = torch.randn(2)
    dones = torch.tensor([0.0, 1.0])
    buffer.add_episode(states=states, actions=actions, rewards=rewards, dones=dones)

    batch = buffer.sample_window(batch_size=4)

    # shapes are always fixed regardless of episode length
    assert batch.history_states.shape == (4, 4, 5)
    assert batch.future_states.shape == (4, 3, 5)
    assert batch.future_mask.shape == (4, 3)
    # at least one sample must have a partial future mask
    assert not batch.future_mask.all(), "All future_masks are True for a 2-step episode — padding is broken."
    # last history slot is always False (current state, no action yet)
    assert not batch.history_action_mask[:, -1].any()


def test_replay_buffer_samples_minimum_one_step_episode() -> None:
    buffer = EpisodeReplayBuffer(context_length=4, prediction_horizon=3)
    states = torch.randn(2, 5)   # 1-step episode: states s_0, s_1
    actions = torch.randn(1, 2)
    rewards = torch.randn(1)
    dones = torch.tensor([1.0])
    buffer.add_episode(states=states, actions=actions, rewards=rewards, dones=dones)

    batch = buffer.sample_window(batch_size=2)

    # Only 1 valid future step; the other 2 are masked
    assert batch.future_mask.shape == (2, 3)
    assert batch.future_mask[:, 0].all(), "First future step must be valid."
    assert not batch.future_mask[:, 1:].any(), "Steps beyond episode end must be masked."
    # History must be mostly padded (only last slot is real state)
    assert not batch.history_state_mask[:, :-1].any(), "Only the last history slot should be real."
    assert batch.history_state_mask[:, -1].all()


def test_meanflow_prediction_splits_transition_and_reward_channels() -> None:
    buffer = EpisodeReplayBuffer(context_length=4, prediction_horizon=3)
    states = torch.randn(8, 5)
    actions = torch.randn(7, 2)
    rewards = torch.randn(7)
    dones = torch.zeros(7)
    buffer.add_episode(states=states, actions=actions, rewards=rewards, dones=dones)

    window = buffer.sample_window(batch_size=2)
    context_encoder = ContextEncoder(obs_dim=5, act_dim=2, hidden_dim=32)
    context = context_encoder(window.history_states, window.history_actions, window.history_action_mask)
    dynamics = MeanFlowDynamicsAdapter(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4)
    noisy_states = torch.randn(2, 3, 5)

    prediction = dynamics(
        context=context,
        noisy_future_states=noisy_states,
        future_actions=window.future_actions,
        r=torch.zeros(2),
        t=torch.ones(2),
        future_action_mask=window.future_mask,
    )

    assert prediction.pred_state_deltas.shape == (2, 3, 5)
    assert prediction.pred_rewards.shape == (2, 3, 1)
