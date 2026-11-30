from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch

from .history import build_history_window, state_mask_from_action_mask
from .schemas import RealReplayWindow

Tensor = torch.Tensor


@dataclass(slots=True)
class Episode:
    states: Tensor
    actions: Tensor
    rewards: Tensor
    dones: Tensor


class EpisodeReplayBuffer:
    """Episode-oriented replay for aligned history/future window sampling.

    Capacity is measured in transitions (individual time steps), not episodes.
    When adding a new episode would exceed capacity, the oldest episodes are
    evicted until the buffer is within capacity.
    """

    def __init__(self, context_length: int, prediction_horizon: int, capacity: int | None = None) -> None:
        self.context_length = context_length
        self.prediction_horizon = prediction_horizon
        self._capacity = capacity
        self._episodes: deque[Episode] = deque()
        self._total_transitions: int = 0

    def add_episode(self, states: Tensor, actions: Tensor, rewards: Tensor, dones: Tensor) -> None:
        if states.ndim != 2 or actions.ndim != 2:
            raise ValueError("states and actions must be rank-2 tensors.")
        if states.shape[0] != actions.shape[0] + 1:
            raise ValueError("Episode states must be one longer than actions.")
        if rewards.shape[0] != actions.shape[0] or dones.shape[0] != actions.shape[0]:
            raise ValueError("Episode rewards and dones must align with actions.")
        n = int(actions.shape[0])
        self._episodes.append(Episode(states=states, actions=actions, rewards=rewards, dones=dones))
        self._total_transitions += n
        if self._capacity is not None:
            while self._total_transitions > self._capacity and len(self._episodes) > 1:
                evicted = self._episodes.popleft()
                self._total_transitions -= int(evicted.actions.shape[0])

    def __len__(self) -> int:
        return len(self._episodes)

    @property
    def num_transitions(self) -> int:
        return self._total_transitions

    def sample_window(self, batch_size: int) -> RealReplayWindow:
        if not self._episodes:
            raise RuntimeError("Cannot sample from an empty replay buffer.")
        windows = [self._sample_single_window() for _ in range(batch_size)]
        return self._stack_windows(windows)

    def _sample_single_window(self) -> RealReplayWindow:
        # Any episode with at least 1 step is valid: history is left-padded with
        # zeros (masked out) when shorter than context_length, and the future
        # window is right-padded when shorter than prediction_horizon.  The WM
        # loss and input already gate on future_target_mask / future_action_mask,
        # so partial windows train only on the steps that actually exist.
        candidates = [ep for ep in self._episodes if ep.actions.shape[0] >= 1]
        if not candidates:
            raise RuntimeError("No episode is long enough for the configured history/future window.")

        episode = candidates[torch.randint(len(candidates), size=(1,)).item()]
        action_index: int = torch.randint(0, episode.actions.shape[0], size=(1,)).item()
        return self._build_window(episode, action_index)

    def _build_window(self, episode: Episode, action_index: int) -> RealReplayWindow:
        state_dim = episode.states.shape[-1]
        action_dim = episode.actions.shape[-1]

        history_states, history_actions, history_action_mask = build_history_window(
            states=episode.states[:action_index + 1],
            actions=episode.actions[:action_index],
            context_length=self.context_length,
            act_dim=action_dim,
        )
        history_state_mask = state_mask_from_action_mask(history_action_mask)

        # Future: steps beyond the episode end are zero with future_mask=False.
        valid_future = min(self.prediction_horizon, episode.actions.shape[0] - action_index)

        future_states = torch.zeros(self.prediction_horizon, state_dim, dtype=episode.states.dtype)
        future_states[:valid_future] = episode.states[action_index + 1:action_index + 1 + valid_future]

        future_actions = torch.zeros(self.prediction_horizon, action_dim, dtype=episode.actions.dtype)
        future_actions[:valid_future] = episode.actions[action_index:action_index + valid_future]

        future_rewards = torch.zeros(self.prediction_horizon, 1, dtype=episode.rewards.dtype)
        future_rewards[:valid_future] = episode.rewards[action_index:action_index + valid_future].unsqueeze(-1)

        future_dones = torch.zeros(self.prediction_horizon, 1, dtype=episode.dones.dtype)
        future_dones[:valid_future] = episode.dones[action_index:action_index + valid_future].unsqueeze(-1)

        future_mask = torch.zeros(self.prediction_horizon, dtype=torch.bool)
        future_mask[:valid_future] = True

        return RealReplayWindow(
            history_states=history_states,
            history_actions=history_actions,
            history_state_mask=history_state_mask,
            history_action_mask=history_action_mask,
            future_states=future_states,
            future_actions=future_actions,
            future_rewards=future_rewards,
            future_dones=future_dones,
            future_mask=future_mask,
            current_state=episode.states[action_index],
        )

    def state_dict(self) -> dict:
        return {
            "context_length": self.context_length,
            "prediction_horizon": self.prediction_horizon,
            "capacity": self._capacity,
            "episodes": [
                {"states": ep.states, "actions": ep.actions, "rewards": ep.rewards, "dones": ep.dones}
                for ep in self._episodes
            ],
        }

    def load_state_dict(self, state: dict) -> None:
        self._episodes = deque(
            Episode(states=ep["states"], actions=ep["actions"], rewards=ep["rewards"], dones=ep["dones"])
            for ep in state["episodes"]
        )
        self._total_transitions = sum(int(ep.actions.shape[0]) for ep in self._episodes)

    @staticmethod
    def _stack_windows(windows: list[RealReplayWindow]) -> RealReplayWindow:
        def stack(name: str) -> Tensor:
            return torch.stack([getattr(window, name) for window in windows], dim=0)

        return RealReplayWindow(
            history_states=stack("history_states"),
            history_actions=stack("history_actions"),
            history_state_mask=stack("history_state_mask"),
            history_action_mask=stack("history_action_mask"),
            future_states=stack("future_states"),
            future_actions=stack("future_actions"),
            future_rewards=stack("future_rewards"),
            future_dones=stack("future_dones"),
            future_mask=stack("future_mask"),
            current_state=stack("current_state"),
        )

