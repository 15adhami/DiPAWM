from __future__ import annotations

import numpy as np
import pytest
import torch
import gymnasium as gym

from dipawm.data import Normalization, build_history_window, state_mask_from_action_mask
from dipawm.envs import GymEnv
from dipawm.models.context import ContextEncoder
from dipawm.models.policy import DiffusionPolicy, GaussianPolicy
from dipawm.rollout import collect_diffusion_policy_episode, collect_gaussian_policy_episode


class TinyContinuousEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(low=-10.0, high=10.0, shape=(3,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self._step = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step = 0
        return np.zeros(3, dtype=np.float32), {}

    def step(self, action):
        self._step += 1
        obs = np.full(3, self._step, dtype=np.float32)
        reward = float(action.sum())
        terminated = self._step >= 4
        truncated = False
        return obs, reward, terminated, truncated, {}


def _unit_stats() -> Normalization:
    return Normalization()


def test_build_history_window_pads_before_the_episode_start_with_zeros() -> None:
    states = [np.ones(3, dtype=np.float32), np.full(3, 2.0, dtype=np.float32)]
    actions = [np.array([0.5, -0.5], dtype=np.float32)]
    history_states, history_actions, history_action_mask = build_history_window(
        states=states,
        actions=actions,
        context_length=4,
        act_dim=2,
    )
    assert history_states.tolist() == [[0.0] * 3, [0.0] * 3, [1.0] * 3, [2.0] * 3]
    assert history_actions.tolist() == [[0.0, 0.0], [0.0, 0.0], [0.5, -0.5], [0.0, 0.0]]
    assert history_action_mask.tolist() == [False, False, True, False]
    assert state_mask_from_action_mask(history_action_mask).tolist() == [False, False, True, True]


def test_build_history_window_rejects_misaligned_inputs() -> None:
    state = np.zeros(3, dtype=np.float32)
    action = np.zeros(2, dtype=np.float32)
    with pytest.raises(ValueError):
        build_history_window(states=[], actions=[], context_length=4, act_dim=2)
    with pytest.raises(ValueError):
        build_history_window(states=[state], actions=[action], context_length=4, act_dim=2)


def test_collect_gaussian_policy_episode() -> None:
    env = GymEnv(TinyContinuousEnv())
    context_encoder = ContextEncoder(obs_dim=3, act_dim=2, hidden_dim=16)
    policy = GaussianPolicy(obs_dim=3, hidden_dim=16, act_dim=2)
    episode = collect_gaussian_policy_episode(
        env=env,
        context_encoder=context_encoder,
        gaussian_policy=policy,
        normalization=_unit_stats(),
        context_length=4,
        device=torch.device("cpu"),
        seed=0,
        deterministic=True,
    )
    assert episode.states.shape[0] == episode.actions.shape[0] + 1
    assert episode.rewards.shape[0] == episode.actions.shape[0]
    assert episode.dones[-1].item() == 1.0


def test_collect_diffusion_policy_episode() -> None:
    env = GymEnv(TinyContinuousEnv())
    context_encoder = ContextEncoder(obs_dim=3, act_dim=2, hidden_dim=16)
    policy = DiffusionPolicy(obs_dim=3, act_dim=2, hidden_dim=16, depth=2, num_heads=4)
    episode = collect_diffusion_policy_episode(
        env=env,
        context_encoder=context_encoder,
        diffusion_policy=policy,
        normalization=_unit_stats(),
        context_length=4,
        action_horizon=3,
        num_policy_flow_steps=2,
        device=torch.device("cpu"),
        seed=0,
        deterministic=True,
    )
    assert episode.states.shape[0] == episode.actions.shape[0] + 1
    assert episode.rewards.shape[0] == episode.actions.shape[0]
    assert episode.dones[-1].item() == 1.0
    assert episode.actions.shape[1] == 2
