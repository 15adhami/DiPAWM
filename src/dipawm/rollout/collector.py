from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from dipawm.data.history import build_history_window
from dipawm.data.replay import Episode
from dipawm.data.schemas import PolicyCondition
from dipawm.data.normalization import Normalization
from dipawm.envs import GymEnv
from dipawm.models.context import ContextEncoder
from dipawm.models.policy import DiffusionPolicy, GaussianPolicy


@dataclass(slots=True)
class EpisodeAccumulator:
    states: list[np.ndarray]
    actions: list[np.ndarray]
    rewards: list[float]
    dones: list[float]

    def to_episode(self) -> Episode:
        return Episode(
            states=torch.as_tensor(np.stack(self.states, axis=0), dtype=torch.float32),
            actions=torch.as_tensor(np.stack(self.actions, axis=0), dtype=torch.float32),
            rewards=torch.as_tensor(np.asarray(self.rewards, dtype=np.float32)),
            dones=torch.as_tensor(np.asarray(self.dones, dtype=np.float32)),
        )


@torch.no_grad()
def collect_gaussian_policy_episode(
    env: GymEnv,
    context_encoder: ContextEncoder,
    gaussian_policy: GaussianPolicy,
    normalization: Normalization,
    context_length: int,
    device: torch.device,
    seed: int | None = None,
    deterministic: bool = False,
    max_steps: int | None = None,
) -> Episode:
    obs, _ = env.reset(seed=seed)
    accumulator = EpisodeAccumulator(states=[obs], actions=[], rewards=[], dones=[])
    step_count = 0

    while True:
        history_states, history_actions, history_action_mask = build_history_window(
            states=accumulator.states,
            actions=accumulator.actions,
            context_length=context_length,
            act_dim=env.spec.act_dim,
        )
        history_states_t = torch.as_tensor(history_states, dtype=torch.float32, device=device).unsqueeze(0)
        history_actions_t = torch.as_tensor(history_actions, dtype=torch.float32, device=device).unsqueeze(0)
        history_action_mask_t = torch.as_tensor(history_action_mask, dtype=torch.bool, device=device).unsqueeze(0)

        normalized_history_states = normalization.normalize_obs(history_states_t)
        context = context_encoder(
            normalized_history_states,
            history_actions_t,
            history_action_mask=history_action_mask_t,
        )
        current_state = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        normalized_current_state = normalization.normalize_obs(current_state)
        condition = PolicyCondition(context=context, current_state=normalized_current_state)
        action_t, _, _, _ = gaussian_policy.sample(condition, deterministic=deterministic)
        action = action_t.squeeze(0).cpu().numpy()
        action = np.clip(action, env.spec.action_low, env.spec.action_high)

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        accumulator.actions.append(action.astype(np.float32))
        accumulator.rewards.append(float(reward))
        accumulator.dones.append(float(terminated))  # truncation ≠ termination: cont=1 for time-limit cutoffs
        accumulator.states.append(next_obs)

        obs = next_obs
        step_count += 1
        if done or (max_steps is not None and step_count >= max_steps):
            break

    return accumulator.to_episode()


@torch.no_grad()
def collect_diffusion_policy_episode(
    env: GymEnv,
    context_encoder: ContextEncoder,
    diffusion_policy: DiffusionPolicy,
    normalization: Normalization,
    context_length: int,
    action_horizon: int,
    num_policy_flow_steps: int,
    device: torch.device,
    seed: int | None = None,
    deterministic: bool = False,
    max_steps: int | None = None,
) -> Episode:
    obs, _ = env.reset(seed=seed)
    accumulator = EpisodeAccumulator(states=[obs], actions=[], rewards=[], dones=[])
    step_count = 0

    while True:
        history_states, history_actions, history_action_mask = build_history_window(
            states=accumulator.states,
            actions=accumulator.actions,
            context_length=context_length,
            act_dim=env.spec.act_dim,
        )
        history_states_t = torch.as_tensor(history_states, dtype=torch.float32, device=device).unsqueeze(0)
        history_actions_t = torch.as_tensor(history_actions, dtype=torch.float32, device=device).unsqueeze(0)
        history_action_mask_t = torch.as_tensor(history_action_mask, dtype=torch.bool, device=device).unsqueeze(0)

        normalized_history_states = normalization.normalize_obs(history_states_t)
        context = context_encoder(
            normalized_history_states,
            history_actions_t,
            history_action_mask=history_action_mask_t,
        )
        current_state = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        normalized_current_state = normalization.normalize_obs(current_state)
        condition = PolicyCondition(context=context, current_state=normalized_current_state)
        action_chunk = diffusion_policy.sample_action_chunk(
            condition=condition,
            horizon=action_horizon,
            num_steps=num_policy_flow_steps,
            deterministic=deterministic,
        )

        done = False
        for step_action in action_chunk.squeeze(0):
            action = step_action.cpu().numpy()
            action = np.clip(action, env.spec.action_low, env.spec.action_high)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            accumulator.actions.append(action.astype(np.float32))
            accumulator.rewards.append(float(reward))
            accumulator.dones.append(float(terminated))  # truncation ≠ termination: cont=1 for time-limit cutoffs
            accumulator.states.append(next_obs)

            obs = next_obs
            step_count += 1
            if done or (max_steps is not None and step_count >= max_steps):
                break

        if done or (max_steps is not None and step_count >= max_steps):
            break

    return accumulator.to_episode()
