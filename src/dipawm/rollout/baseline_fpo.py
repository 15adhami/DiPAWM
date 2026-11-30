from __future__ import annotations

from dataclasses import dataclass

import torch

from dipawm.data.normalization import Normalization
from dipawm.envs import GymEnv
from dipawm.models.policy.baseline_flow import BaselineFlowPolicy
from dipawm.rollout.chunk import execute_action_chunk


@dataclass(slots=True)
class BaselineFpoEpisode:
    """Per-chunk-decision data collected from one real episode."""

    current_states: torch.Tensor   # [N, obs_dim]  normalized state at chunk start
    next_states: torch.Tensor      # [N, obs_dim]  normalized state at chunk end
    action_chunks: torch.Tensor    # [N, K, act_dim]
    chunk_rewards: torch.Tensor    # [N]  within-chunk discounted reward
    discounts: torch.Tensor        # [N]  0 if terminated, else gamma^(env steps to the next state)
    flow_loss_eps: torch.Tensor    # [N, S, K, act_dim]
    flow_loss_t: torch.Tensor      # [N, S, 1]
    initial_flow_loss: torch.Tensor  # [N, S]
    episode_return: float          # undiscounted sum of env rewards


@dataclass(slots=True)
class BaselineFpoRolloutBatch:
    """Annotated chunk decisions ready for policy and value updates."""

    current_states: torch.Tensor   # [N, obs_dim]
    next_states: torch.Tensor      # [N, obs_dim]
    action_chunks: torch.Tensor    # [N, K, act_dim]
    chunk_rewards: torch.Tensor    # [N, 1]
    discounts: torch.Tensor        # [N, 1]
    flow_loss_eps: torch.Tensor    # [N, S, K, act_dim]
    flow_loss_t: torch.Tensor      # [N, S, 1]
    initial_flow_loss: torch.Tensor  # [N, S]
    advantages: torch.Tensor | None = None    # [N, 1]
    value_targets: torch.Tensor | None = None  # [N, 1]


@torch.no_grad()
def collect_baseline_fpo_episode(
    env: GymEnv,
    policy: BaselineFlowPolicy,
    normalization: Normalization,
    action_horizon: int,
    fpo_samples: int,
    num_policy_flow_steps: int,
    gamma: float,
    device: torch.device,
    seed: int | None = None,
    deterministic: bool = False,
    max_steps: int | None = None,
) -> BaselineFpoEpisode:
    obs, _ = env.reset(seed=seed)

    current_states_list: list[torch.Tensor] = []
    next_states_list: list[torch.Tensor] = []
    action_chunks_list: list[torch.Tensor] = []
    chunk_rewards_list: list[float] = []
    discounts_list: list[float] = []
    flow_eps_list: list[torch.Tensor] = []
    flow_t_list: list[torch.Tensor] = []
    initial_loss_list: list[torch.Tensor] = []

    step_count = 0
    episode_return = 0.0

    while True:
        current_state_t = normalization.normalize_obs(
            torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        )

        action_chunk, flow_info = policy.sample_action_chunk_with_info(
            current_state=current_state_t,
            horizon=action_horizon,
            sample_count=fpo_samples,
            num_steps=num_policy_flow_steps,
            deterministic=deterministic,
        )

        chunk = execute_action_chunk(env, action_chunk.squeeze(0), gamma, step_count, max_steps)
        obs = chunk.observations[-1]
        episode_return += chunk.reward_sum
        step_count += len(chunk.actions)

        next_state_t = normalization.normalize_obs(
            torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        )

        current_states_list.append(current_state_t)
        next_states_list.append(next_state_t)
        action_chunks_list.append(action_chunk)
        chunk_rewards_list.append(chunk.discounted_reward)
        discounts_list.append(chunk.bootstrap_discount)
        flow_eps_list.append(flow_info.loss_eps)
        flow_t_list.append(flow_info.loss_t)
        initial_loss_list.append(flow_info.initial_flow_loss)

        if chunk.episode_over:
            break

    return BaselineFpoEpisode(
        current_states=torch.cat(current_states_list, dim=0),
        next_states=torch.cat(next_states_list, dim=0),
        action_chunks=torch.cat(action_chunks_list, dim=0),
        chunk_rewards=torch.tensor(chunk_rewards_list, dtype=torch.float32, device=device),
        discounts=torch.tensor(discounts_list, dtype=torch.float32, device=device),
        flow_loss_eps=torch.cat(flow_eps_list, dim=0),
        flow_loss_t=torch.cat(flow_t_list, dim=0),
        initial_flow_loss=torch.cat(initial_loss_list, dim=0),
        episode_return=episode_return,
    )


def merge_baseline_fpo_batches(batches: list[BaselineFpoRolloutBatch]) -> BaselineFpoRolloutBatch:
    if not batches:
        raise ValueError("Cannot merge an empty list of batches.")
    return BaselineFpoRolloutBatch(
        current_states=torch.cat([b.current_states for b in batches], dim=0),
        next_states=torch.cat([b.next_states for b in batches], dim=0),
        action_chunks=torch.cat([b.action_chunks for b in batches], dim=0),
        chunk_rewards=torch.cat([b.chunk_rewards for b in batches], dim=0),
        discounts=torch.cat([b.discounts for b in batches], dim=0),
        flow_loss_eps=torch.cat([b.flow_loss_eps for b in batches], dim=0),
        flow_loss_t=torch.cat([b.flow_loss_t for b in batches], dim=0),
        initial_flow_loss=torch.cat([b.initial_flow_loss for b in batches], dim=0),
        advantages=torch.cat([b.advantages for b in batches], dim=0) if batches[0].advantages is not None else None,
        value_targets=torch.cat([b.value_targets for b in batches], dim=0) if batches[0].value_targets is not None else None,
    )
