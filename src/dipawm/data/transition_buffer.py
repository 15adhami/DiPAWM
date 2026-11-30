from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(slots=True)
class TransitionSample:
    states: torch.Tensor         # [B, obs_dim]
    noises: torch.Tensor         # [B, noise_dim]
    next_states: torch.Tensor    # [B, obs_dim]
    rewards: torch.Tensor        # [B, 1]
    discounts: torch.Tensor      # [B, 1]  0 if terminated, else gamma^(env steps to the next state)


@dataclass(slots=True)
class ContextTransitionSample:
    history_states: torch.Tensor            # [B, H, obs_dim]
    history_actions: torch.Tensor           # [B, H, act_dim]
    history_action_mask: torch.Tensor       # [B, H]
    current_states: torch.Tensor            # [B, obs_dim]
    noises: torch.Tensor                    # [B, noise_dim]
    next_history_states: torch.Tensor       # [B, H, obs_dim]
    next_history_actions: torch.Tensor      # [B, H, act_dim]
    next_history_action_mask: torch.Tensor  # [B, H]
    next_current_states: torch.Tensor       # [B, obs_dim]
    rewards: torch.Tensor                   # [B, 1]
    discounts: torch.Tensor                 # [B, 1]  0 if terminated, else gamma^(env steps to the next state)


class TransitionReplayBuffer:
    """Flat replay buffer for DSRL baseline (no history context)."""

    def __init__(self, capacity: int, obs_dim: int, noise_dim: int) -> None:
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.noise_dim = noise_dim
        self._states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._noises = np.zeros((capacity, noise_dim), dtype=np.float32)
        self._next_states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._rewards = np.zeros((capacity, 1), dtype=np.float32)
        self._discounts = np.zeros((capacity, 1), dtype=np.float32)
        self._ptr = 0
        self._size = 0

    def add(
        self,
        state: np.ndarray,
        noise: np.ndarray,
        next_state: np.ndarray,
        reward: float,
        discount: float,
    ) -> None:
        i = self._ptr
        self._states[i] = state
        self._noises[i] = noise
        self._next_states[i] = next_state
        self._rewards[i, 0] = reward
        self._discounts[i, 0] = discount
        self._ptr = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> TransitionSample:
        if self._size < batch_size:
            raise ValueError(f"Buffer has {self._size} transitions, need {batch_size}.")
        idx = np.random.randint(0, self._size, size=batch_size)
        return TransitionSample(
            states=torch.as_tensor(self._states[idx], device=device),
            noises=torch.as_tensor(self._noises[idx], device=device),
            next_states=torch.as_tensor(self._next_states[idx], device=device),
            rewards=torch.as_tensor(self._rewards[idx], device=device),
            discounts=torch.as_tensor(self._discounts[idx], device=device),
        )

    def __len__(self) -> int:
        return self._size


class ContextTransitionReplayBuffer:
    """Replay buffer storing full history windows for Stage 2 DSRL context encoding."""

    def __init__(self, capacity: int, context_length: int, obs_dim: int, act_dim: int, noise_dim: int) -> None:
        self.capacity = capacity
        self.context_length = context_length
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.noise_dim = noise_dim
        self._h_states = np.zeros((capacity, context_length, obs_dim), dtype=np.float32)
        self._h_actions = np.zeros((capacity, context_length, act_dim), dtype=np.float32)
        self._h_act_mask = np.zeros((capacity, context_length), dtype=bool)
        self._current_states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._noises = np.zeros((capacity, noise_dim), dtype=np.float32)
        self._nh_states = np.zeros((capacity, context_length, obs_dim), dtype=np.float32)
        self._nh_actions = np.zeros((capacity, context_length, act_dim), dtype=np.float32)
        self._nh_act_mask = np.zeros((capacity, context_length), dtype=bool)
        self._next_current_states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._rewards = np.zeros((capacity, 1), dtype=np.float32)
        self._discounts = np.zeros((capacity, 1), dtype=np.float32)
        self._ptr = 0
        self._size = 0

    def add(
        self,
        history_states: np.ndarray,
        history_actions: np.ndarray,
        history_action_mask: np.ndarray,
        current_state: np.ndarray,
        noise: np.ndarray,
        next_history_states: np.ndarray,
        next_history_actions: np.ndarray,
        next_history_action_mask: np.ndarray,
        next_current_state: np.ndarray,
        reward: float,
        discount: float,
    ) -> None:
        i = self._ptr
        self._h_states[i] = history_states
        self._h_actions[i] = history_actions
        self._h_act_mask[i] = history_action_mask
        self._current_states[i] = current_state
        self._noises[i] = noise
        self._nh_states[i] = next_history_states
        self._nh_actions[i] = next_history_actions
        self._nh_act_mask[i] = next_history_action_mask
        self._next_current_states[i] = next_current_state
        self._rewards[i, 0] = reward
        self._discounts[i, 0] = discount
        self._ptr = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> ContextTransitionSample:
        if self._size < batch_size:
            raise ValueError(f"Buffer has {self._size} transitions, need {batch_size}.")
        idx = np.random.randint(0, self._size, size=batch_size)
        return ContextTransitionSample(
            history_states=torch.as_tensor(self._h_states[idx], device=device),
            history_actions=torch.as_tensor(self._h_actions[idx], device=device),
            history_action_mask=torch.as_tensor(self._h_act_mask[idx], device=device),
            current_states=torch.as_tensor(self._current_states[idx], device=device),
            noises=torch.as_tensor(self._noises[idx], device=device),
            next_history_states=torch.as_tensor(self._nh_states[idx], device=device),
            next_history_actions=torch.as_tensor(self._nh_actions[idx], device=device),
            next_history_action_mask=torch.as_tensor(self._nh_act_mask[idx], device=device),
            next_current_states=torch.as_tensor(self._next_current_states[idx], device=device),
            rewards=torch.as_tensor(self._rewards[idx], device=device),
            discounts=torch.as_tensor(self._discounts[idx], device=device),
        )

    def __len__(self) -> int:
        return self._size
