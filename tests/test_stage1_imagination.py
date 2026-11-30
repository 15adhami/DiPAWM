from __future__ import annotations

import torch

from dipawm.data import ImaginationBuffer, Normalization
from dipawm.models.context import ContextEncoder
from dipawm.models.dynamics import MeanFlowDynamicsAdapter
from dipawm.models.policy import GaussianPolicy
from dipawm.models.value import ValueModel
from dipawm.rollout import imagine_rollout
from dipawm.trainers import Stage1Trainer
from dipawm.utils import create_adamw


def _unit_stats(obs_dim: int, act_dim: int) -> Normalization:
    return Normalization()


def test_imagine_one_step_returns_valid_shapes() -> None:  # single-step rollout via imagine_rollout
    obs_dim = 5
    act_dim = 2
    hidden_dim = 32
    horizon = 4
    batch_size = 3

    context_encoder = ContextEncoder(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim)
    dynamics = MeanFlowDynamicsAdapter(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim, depth=2, num_heads=4)
    policy = GaussianPolicy(obs_dim=obs_dim, hidden_dim=hidden_dim, act_dim=act_dim)
    normalization = _unit_stats(obs_dim, act_dim)

    history_states = torch.randn(batch_size, horizon, obs_dim)
    history_actions = torch.randn(batch_size, horizon, act_dim)
    history_action_mask = torch.ones(batch_size, horizon, dtype=torch.bool)
    history_action_mask[:, -1] = False

    rollout = imagine_rollout(
        context_encoder=context_encoder,
        dynamics_adapter=dynamics,
        gaussian_policy=policy,
        normalization=normalization,
        history_states=history_states,
        history_actions=history_actions,
        history_action_mask=history_action_mask,
        rollout_horizon=1,
        sampling_schedule=[1.0, 0.5, 0.0],
    )

    assert rollout.current_state.shape == (batch_size, obs_dim)
    assert rollout.proposed_actions.shape == (batch_size, act_dim)
    assert rollout.rewards.shape == (batch_size, 1)
    assert rollout.next_states.shape == (batch_size, obs_dim)
    assert rollout.continuation.shape == (batch_size, 1)


def test_imagination_buffer_and_stage1_trainer() -> None:
    obs_dim = 5
    act_dim = 2
    hidden_dim = 32
    horizon = 4
    batch_size = 3

    trainer = Stage1Trainer(
        context_encoder=ContextEncoder(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim),
        dynamics_adapter=MeanFlowDynamicsAdapter(
            obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim, depth=2, num_heads=4
        ),
        gaussian_policy=GaussianPolicy(obs_dim=obs_dim, hidden_dim=hidden_dim, act_dim=act_dim),
        value_model=ValueModel(obs_dim=obs_dim, hidden_dim=hidden_dim),
        normalization=_unit_stats(obs_dim, act_dim),
    )

    history_states = torch.randn(batch_size, horizon, obs_dim)
    history_actions = torch.randn(batch_size, horizon, act_dim)
    history_action_mask = torch.ones(batch_size, horizon, dtype=torch.bool)
    history_action_mask[:, -1] = False

    buffer = trainer.build_imagination_buffer(
        history_states=history_states,
        history_actions=history_actions,
        history_action_mask=history_action_mask,
        rollout_horizon=2,
        sampling_schedule=[1.0, 0.0],
    )
    assert isinstance(buffer, ImaginationBuffer)
    assert len(buffer) == batch_size * 2

    sample = buffer.sample(batch_size=2)
    assert sample.current_state.shape == (2, obs_dim)
    assert sample.proposed_actions.shape == (2, act_dim)


def test_stage1_annotation_and_update() -> None:
    obs_dim = 5
    act_dim = 2
    hidden_dim = 32
    horizon = 4
    batch_size = 3

    gaussian_policy = GaussianPolicy(obs_dim=obs_dim, hidden_dim=hidden_dim, act_dim=act_dim)
    value_model = ValueModel(obs_dim=obs_dim, hidden_dim=hidden_dim)
    trainer = Stage1Trainer(
        context_encoder=ContextEncoder(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim),
        dynamics_adapter=MeanFlowDynamicsAdapter(
            obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim, depth=2, num_heads=4
        ),
        gaussian_policy=gaussian_policy,
        value_model=value_model,
        normalization=_unit_stats(obs_dim, act_dim),
        policy_optimizer=create_adamw(gaussian_policy.parameters(), lr=1e-3),
        value_optimizer=create_adamw(value_model.parameters(), lr=1e-3),
    )

    history_states = torch.randn(batch_size, horizon, obs_dim)
    history_actions = torch.randn(batch_size, horizon, act_dim)
    history_action_mask = torch.ones(batch_size, horizon, dtype=torch.bool)
    history_action_mask[:, -1] = False

    buffer = trainer.build_imagination_buffer(
        history_states=history_states,
        history_actions=history_actions,
        history_action_mask=history_action_mask,
        rollout_horizon=2,
        sampling_schedule=[1.0, 0.0],
    )
    annotated = trainer.annotate_imagination_batch(buffer.as_batch())
    assert annotated.advantages is None   # intentionally cleared — BPTT actor recomputes it live
    assert annotated.value_targets is not None

    metrics = trainer.update_actor_and_value(annotated)
    assert "policy_loss" in metrics
    assert "value_loss" in metrics


def test_lambda_returns_shape_and_finiteness() -> None:
    obs_dim = 5
    act_dim = 2
    hidden_dim = 32
    trainer = Stage1Trainer(
        context_encoder=ContextEncoder(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim),
        dynamics_adapter=MeanFlowDynamicsAdapter(
            obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim, depth=2, num_heads=4
        ),
        gaussian_policy=GaussianPolicy(obs_dim=obs_dim, hidden_dim=hidden_dim, act_dim=act_dim),
        value_model=ValueModel(obs_dim=obs_dim, hidden_dim=hidden_dim),
        normalization=_unit_stats(obs_dim, act_dim),
        lambda_return=0.95,
    )
    trainer.last_rollout_batch_size = 3
    trainer.last_rollout_horizon = 2
    rewards = torch.randn(6, 1)
    continuation = torch.sigmoid(torch.randn(6, 1))
    values = torch.randn(6, 1)
    next_values = torch.randn(6, 1)

    targets = trainer.compute_lambda_returns(
        rewards=rewards,
        continuation=continuation,
        next_values=next_values,
    )
    assert targets.shape == (6, 1)
    assert torch.isfinite(targets).all()
