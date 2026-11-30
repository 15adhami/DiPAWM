from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np


@dataclass(slots=True)
class EnvSpec:
    obs_dim: int
    act_dim: int
    action_low: np.ndarray
    action_high: np.ndarray


class GymEnv:
    """Small wrapper around a Gymnasium env with explicit continuous-control assumptions."""

    def __init__(self, env: gym.Env) -> None:
        self.env = env
        obs_space = env.observation_space
        act_space = env.action_space
        if not isinstance(obs_space, gym.spaces.Box):
            raise ValueError("GymEnv currently supports only Box observation spaces.")
        if not isinstance(act_space, gym.spaces.Box):
            raise ValueError("GymEnv currently supports only Box action spaces.")
        if len(obs_space.shape) != 1 or len(act_space.shape) != 1:
            raise ValueError("GymEnv currently supports only flat state observations and actions.")

        self.spec = EnvSpec(
            obs_dim=int(obs_space.shape[0]),
            act_dim=int(act_space.shape[0]),
            action_low=act_space.low.astype(np.float32),
            action_high=act_space.high.astype(np.float32),
        )

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed)
        return np.asarray(obs, dtype=np.float32), info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        return np.asarray(obs, dtype=np.float32), float(reward), bool(terminated), bool(truncated), info

    def close(self) -> None:
        self.env.close()


def make_gym_env(env_id: str, render_mode: str | None = None) -> GymEnv:
    env = gym.make(env_id, render_mode=render_mode)
    return GymEnv(env)
