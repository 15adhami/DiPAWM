from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from dipawm.envs import GymEnv


@dataclass(slots=True)
class ExecutedChunk:
    """What happened when an action chunk was run in the real environment."""

    actions: list[np.ndarray]       # executed (clipped) actions, one per env step
    observations: list[np.ndarray]  # observation after each executed action
    discounted_reward: float        # sum of gamma^i * reward_i
    reward_sum: float               # undiscounted
    bootstrap_discount: float       # weight of the value after the last step: 0 if terminated, else gamma^steps
    episode_over: bool              # the env ended the episode, or max_steps was reached


def execute_action_chunk(
    env: GymEnv,
    action_chunk: torch.Tensor,
    gamma: float,
    steps_taken: int,
    max_steps: int | None = None,
) -> ExecutedChunk:
    """Run a [K, act_dim] chunk open-loop until it is used up or the episode is over.

    steps_taken counts the episode's env steps before this chunk; max_steps limits the whole episode.
    A time limit (truncation or max_steps) ends the episode but keeps the next state's value.
    """
    actions: list[np.ndarray] = []
    observations: list[np.ndarray] = []
    discounted_reward = 0.0
    reward_sum = 0.0
    discount = 1.0

    for planned_action in action_chunk:
        action = np.clip(
            planned_action.cpu().numpy(), env.spec.action_low, env.spec.action_high
        ).astype(np.float32)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        actions.append(action)
        observations.append(next_obs.astype(np.float32))
        discounted_reward += discount * float(reward)
        reward_sum += float(reward)
        discount *= gamma

        out_of_steps = max_steps is not None and steps_taken + len(actions) >= max_steps
        episode_over = terminated or truncated or out_of_steps
        if episode_over:
            break

    return ExecutedChunk(
        actions=actions,
        observations=observations,
        discounted_reward=discounted_reward,
        reward_sum=reward_sum,
        bootstrap_discount=0.0 if terminated else discount,
        episode_over=episode_over,
    )
