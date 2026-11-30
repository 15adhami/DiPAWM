from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from dipawm.data.replay import Episode


@dataclass(slots=True)
class EvalResult:
    num_episodes: int
    mean_return: float
    std_return: float
    min_return: float
    max_return: float
    episode_returns: list[float]
    episode_lengths: list[int]


def run_eval_episodes(
    collect_fn: Callable[[int], Episode],
    num_episodes: int,
    seed_offset: int = 0,
) -> EvalResult:
    episode_returns: list[float] = []
    episode_lengths: list[int] = []
    for i in range(num_episodes):
        episode = collect_fn(seed_offset + i)
        episode_returns.append(float(episode.rewards.sum()))
        episode_lengths.append(int(episode.rewards.shape[0]))
    arr = np.array(episode_returns, dtype=np.float64)
    return EvalResult(
        num_episodes=num_episodes,
        mean_return=float(arr.mean()),
        std_return=float(arr.std()),
        min_return=float(arr.min()),
        max_return=float(arr.max()),
        episode_returns=episode_returns,
        episode_lengths=episode_lengths,
    )


def print_eval_summary(result: EvalResult, label: str = "") -> None:
    prefix = f"[{label}] " if label else ""
    print(
        f"{prefix}n={result.num_episodes} "
        f"mean={result.mean_return:.2f} "
        f"std={result.std_return:.2f} "
        f"min={result.min_return:.2f} "
        f"max={result.max_return:.2f}"
    )
    for i, (ret, length) in enumerate(zip(result.episode_returns, result.episode_lengths)):
        print(f"  episode {i:>3}: return={ret:>10.2f}  length={length}")


def save_eval_result(result: EvalResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
