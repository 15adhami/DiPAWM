from __future__ import annotations

from pathlib import Path

import torch

from .replay import Episode


def load_offline_episodes(path: str | Path) -> list[Episode]:
    """Load offline episodes from a repo-local torch artifact.

    Expected file format is a torch-saved dict with:

    - `episodes`: list of episode dicts

    Each episode dict must contain:

    - `states`: `[T + 1, obs_dim]`
    - `actions`: `[T, act_dim]`
    - `rewards`: `[T]` or `[T, 1]`
    - `dones`: `[T]` or `[T, 1]`
    """

    payload = torch.load(Path(path), map_location="cpu")
    if not isinstance(payload, dict) or "episodes" not in payload:
        raise ValueError("Offline dataset must be a torch-saved dict with an `episodes` field.")

    episodes_raw = payload["episodes"]
    if not isinstance(episodes_raw, list):
        raise ValueError("Offline dataset `episodes` must be a list.")

    episodes: list[Episode] = []
    for index, item in enumerate(episodes_raw):
        if not isinstance(item, dict):
            raise ValueError(f"Episode {index} must be a dict.")
        states = _to_float_tensor(item["states"], expected_rank=2, name=f"episodes[{index}].states")
        actions = _to_float_tensor(item["actions"], expected_rank=2, name=f"episodes[{index}].actions")
        rewards = _to_float_tensor(item["rewards"], name=f"episodes[{index}].rewards").reshape(-1)
        dones = _to_float_tensor(item["dones"], name=f"episodes[{index}].dones").reshape(-1)

        if states.shape[0] != actions.shape[0] + 1:
            raise ValueError(f"Episode {index} has invalid state/action lengths.")
        if rewards.shape[0] != actions.shape[0] or dones.shape[0] != actions.shape[0]:
            raise ValueError(f"Episode {index} has invalid reward/done lengths.")

        episodes.append(Episode(states=states, actions=actions, rewards=rewards, dones=dones))
    return episodes


def _to_float_tensor(value: object, name: str, expected_rank: int | None = None) -> torch.Tensor:
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    tensor = tensor.to(dtype=torch.float32)
    if expected_rank is not None and tensor.ndim != expected_rank:
        raise ValueError(f"{name} must have rank {expected_rank}, got {tensor.ndim}.")
    return tensor
