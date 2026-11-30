from __future__ import annotations

import torch

from dipawm.data.schemas import ContextEncoding, FlowActionInfo, PolicyCondition, Stage2RolloutBatch
from dipawm.models.policy import DiffusionPolicy
from dipawm.objectives import FpoLoss


def test_diffusion_policy_compute_flow_matching_loss() -> None:
    policy = DiffusionPolicy(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4)
    context = ContextEncoding(tokens=torch.randn(3, 4, 32), pooled=torch.randn(3, 32))
    condition = PolicyCondition(context=context, current_state=torch.randn(3, 5))
    target_actions = torch.randn(3, 4, 2)
    eps = torch.randn(3, 5, 4, 2)
    t = torch.rand(3, 5, 1)

    losses = policy.compute_flow_matching_loss(condition, target_actions, eps, t, reduce_samples=False)
    assert losses.shape == (3, 5)
    assert torch.isfinite(losses).all()


def test_diffusion_policy_samples_full_action_chunk() -> None:
    policy = DiffusionPolicy(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4)
    context = ContextEncoding(tokens=torch.randn(3, 4, 32), pooled=torch.randn(3, 32))
    condition = PolicyCondition(context=context, current_state=torch.randn(3, 5))

    action_chunk, action_info = policy.sample_action_chunk_with_info(
        condition=condition,
        horizon=4,
        sample_count=5,
        num_steps=3,
    )
    assert action_chunk.shape == (3, 4, 2)
    assert action_info.loss_eps.shape == (3, 5, 4, 2)
    assert action_info.loss_t.shape == (3, 5, 1)
    assert action_info.initial_flow_loss.shape == (3, 5)


def test_fpo_loss_computes_scalar_outputs() -> None:
    batch_size = 6
    context = ContextEncoding(tokens=torch.randn(batch_size, 4, 32), pooled=torch.randn(batch_size, 32))
    next_context = ContextEncoding(tokens=torch.randn(batch_size, 4, 32), pooled=torch.randn(batch_size, 32))
    action_chunk = torch.randn(batch_size, 4, 2)
    eps = torch.randn(batch_size, 5, 4, 2)
    t = torch.rand(batch_size, 5, 1)
    initial_flow_loss = torch.rand(batch_size, 5)

    batch = Stage2RolloutBatch(
        current_state=torch.randn(batch_size, 5),
        next_states=torch.randn(batch_size, 5),
        action_chunk=action_chunk,
        rewards=torch.randn(batch_size, 1),
        continuation=torch.sigmoid(torch.randn(batch_size, 1)),
        context=context,
        next_context=next_context,
        action_info=FlowActionInfo(loss_eps=eps, loss_t=t, initial_flow_loss=initial_flow_loss),
        advantages=torch.randn(batch_size, 1),
        value_targets=torch.randn(batch_size, 1),
    )
    policy = DiffusionPolicy(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4)
    loss_fn = FpoLoss()

    losses = loss_fn(policy=policy, batch=batch)
    assert set(losses.keys()) == {"policy_loss", "ratio_mean", "clipped_ratio_mean", "ratio_min", "ratio_max"}
    for value in losses.values():
        assert value.ndim == 0
        assert torch.isfinite(value)
