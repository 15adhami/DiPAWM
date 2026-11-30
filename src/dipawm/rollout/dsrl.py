from __future__ import annotations

import numpy as np
import torch

from dipawm.data.history import build_history_window
from dipawm.data.normalization import Normalization
from dipawm.data.schemas import PolicyCondition
from dipawm.data.transition_buffer import ContextTransitionReplayBuffer, TransitionReplayBuffer
from dipawm.envs import GymEnv
from dipawm.models.context import ContextEncoder
from dipawm.models.dsrl import DsrlActor
from dipawm.models.policy import DiffusionPolicy
from dipawm.models.policy.baseline_flow import BaselineFlowPolicy
from dipawm.rollout.chunk import execute_action_chunk


@torch.no_grad()
def collect_baseline_dsrl_episode(
    env: GymEnv,
    policy: BaselineFlowPolicy,
    actor: DsrlActor,
    normalization: Normalization,
    buffer: TransitionReplayBuffer,
    action_horizon: int,
    num_policy_flow_steps: int,
    gamma: float,
    device: torch.device | str,
    seed: int | None = None,
    max_steps: int | None = None,
    explore_random: bool = False,
) -> float:
    obs, _ = env.reset(seed=seed)
    total_return = 0.0
    step_count = 0

    while True:
        current_obs = obs.astype(np.float32)
        obs_t = torch.as_tensor(current_obs, dtype=torch.float32, device=device).unsqueeze(0)
        norm_obs_t = normalization.normalize_obs(obs_t)

        if explore_random:
            noise_dim = actor.noise_dim
            noise_flat_np = np.random.uniform(
                -actor.action_magnitude, actor.action_magnitude, (noise_dim,)
            ).astype(np.float32)
            noise_flat_t = torch.as_tensor(noise_flat_np, device=device).unsqueeze(0)
        else:
            noise_flat_t, _ = actor.sample(norm_obs_t)
            noise_flat_np = noise_flat_t.squeeze(0).cpu().numpy()

        initial_noise = noise_flat_t.reshape(1, action_horizon, env.spec.act_dim)
        action_chunk = policy.sample_action_chunk_from_noise(
            current_state=norm_obs_t,
            initial_noise=initial_noise,
            num_steps=num_policy_flow_steps,
        )  # [1, K, act_dim]

        chunk = execute_action_chunk(env, action_chunk.squeeze(0), gamma, step_count, max_steps)
        obs = chunk.observations[-1]
        total_return += chunk.reward_sum
        step_count += len(chunk.actions)

        buffer.add(
            state=current_obs,
            noise=noise_flat_np,
            next_state=obs,
            reward=chunk.discounted_reward,
            discount=chunk.bootstrap_discount,
        )

        if chunk.episode_over:
            break

    return total_return


@torch.no_grad()
def collect_context_dsrl_episode(
    env: GymEnv,
    context_encoder: ContextEncoder,
    diffusion_policy: DiffusionPolicy,
    actor: DsrlActor,
    normalization: Normalization,
    buffer: ContextTransitionReplayBuffer,
    context_length: int,
    action_horizon: int,
    num_policy_flow_steps: int,
    gamma: float,
    device: torch.device | str,
    seed: int | None = None,
    max_steps: int | None = None,
    explore_random: bool = False,
) -> float:
    obs, _ = env.reset(seed=seed)
    obs = obs.astype(np.float32)
    states_list: list[np.ndarray] = [obs]
    actions_list: list[np.ndarray] = []
    total_return = 0.0
    step_count = 0

    while True:
        current_obs = obs

        h_states, h_actions, h_act_mask = build_history_window(
            states=states_list,
            actions=actions_list,
            context_length=context_length,
            act_dim=env.spec.act_dim,
        )

        h_states_t = torch.as_tensor(h_states, dtype=torch.float32, device=device).unsqueeze(0)
        h_actions_t = torch.as_tensor(h_actions, dtype=torch.float32, device=device).unsqueeze(0)
        h_act_mask_t = torch.as_tensor(h_act_mask, dtype=torch.bool, device=device).unsqueeze(0)

        norm_h_states = normalization.normalize_obs(h_states_t)
        context = context_encoder(norm_h_states, h_actions_t, history_action_mask=h_act_mask_t)

        current_state_t = torch.as_tensor(current_obs, dtype=torch.float32, device=device).unsqueeze(0)
        norm_current_state = normalization.normalize_obs(current_state_t)

        features = torch.cat([norm_current_state, context.pooled], dim=-1)  # [1, obs_dim+hidden_dim]

        if explore_random:
            noise_flat_np = np.random.uniform(
                -actor.action_magnitude, actor.action_magnitude, (actor.noise_dim,)
            ).astype(np.float32)
            noise_flat_t = torch.as_tensor(noise_flat_np, device=device).unsqueeze(0)
        else:
            noise_flat_t, _ = actor.sample(features)
            noise_flat_np = noise_flat_t.squeeze(0).cpu().numpy()

        initial_noise = noise_flat_t.reshape(1, action_horizon, env.spec.act_dim)
        condition = PolicyCondition(context=context, current_state=norm_current_state)
        action_chunk = diffusion_policy.sample_action_chunk_from_noise(
            condition=condition,
            initial_noise=initial_noise,
            num_steps=num_policy_flow_steps,
        )  # [1, K, act_dim]

        chunk = execute_action_chunk(env, action_chunk.squeeze(0), gamma, step_count, max_steps)
        actions_list.extend(chunk.actions)
        states_list.extend(chunk.observations)
        obs = chunk.observations[-1]
        total_return += chunk.reward_sum
        step_count += len(chunk.actions)

        nh_states, nh_actions, nh_act_mask = build_history_window(
            states=states_list,
            actions=actions_list,
            context_length=context_length,
            act_dim=env.spec.act_dim,
        )

        buffer.add(
            history_states=h_states.numpy(),
            history_actions=h_actions.numpy(),
            history_action_mask=h_act_mask.numpy(),
            current_state=current_obs,
            noise=noise_flat_np,
            next_history_states=nh_states.numpy(),
            next_history_actions=nh_actions.numpy(),
            next_history_action_mask=nh_act_mask.numpy(),
            next_current_state=obs,
            reward=chunk.discounted_reward,
            discount=chunk.bootstrap_discount,
        )

        if chunk.episode_over:
            break

    return total_return
