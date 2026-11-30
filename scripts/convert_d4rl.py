"""Convert a D4RL offline dataset to the DiPA-WM episode format.

Usage (from project root):

  # From a D4RL environment name (requires d4rl package):
  python scripts/convert_d4rl.py --env-id hopper-medium-v2 --output data/hopper-medium-v2.pt

  # From a minari dataset (requires minari package; pass --use-minari explicitly):
  python scripts/convert_d4rl.py --env-id D4RL/hopper/medium-v2 --use-minari --output data/hopper-medium-v2.pt

  # From a D4RL HDF5 file directly (no d4rl package needed):
  python scripts/convert_d4rl.py --hdf5-path ~/.d4rl/datasets/hopper-medium-v2.hdf5 --output data/hopper-medium-v2.pt

Output format (torch-saved dict):
  {
    "episodes": [
      {
        "states":  Tensor[T+1, obs_dim],   # obs_0 through obs_T (includes terminal next-obs)
        "actions": Tensor[T, act_dim],
        "rewards": Tensor[T],
        "dones":   Tensor[T],              # 1.0 only on true terminal (not timeout)
      },
      ...
    ],
    "metadata": {
      "env_id": str,
      "num_episodes": int,
      "total_transitions": int,
      "obs_dim": int,
      "act_dim": int,
    }
  }

Note on dones: only true environment terminations are marked done=1. Time-limit
truncations (timeouts) are marked done=0 so the bootstrap target is not zeroed out.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    args = parse_args()

    if args.hdf5_path:
        data = _load_hdf5(args.hdf5_path)
        env_id = args.env_id or Path(args.hdf5_path).stem
    elif args.env_id:
        data = _load_via_minari(args.env_id) if args.use_minari else _load_via_d4rl(args.env_id)
        env_id = args.env_id
    else:
        raise SystemExit("Provide --env-id or --hdf5-path.")

    observations = np.asarray(data["observations"], dtype=np.float32)
    actions = np.asarray(data["actions"], dtype=np.float32)
    rewards = np.asarray(data["rewards"], dtype=np.float32).ravel()
    terminals = np.asarray(data["terminals"], dtype=bool).ravel()
    timeouts = np.asarray(data["timeouts"] if "timeouts" in data else np.zeros_like(terminals), dtype=bool).ravel()

    if "next_observations" in data:
        next_observations = np.asarray(data["next_observations"], dtype=np.float32)
    else:
        # Reconstruct: next_obs[i] = obs[i+1] for non-terminal; last obs reused for terminal.
        next_observations = np.empty_like(observations)
        next_observations[:-1] = observations[1:]
        next_observations[-1] = observations[-1]
        print("Warning: next_observations not found in dataset — reconstructed from obs[i+1].")

    episodes = _split_into_episodes(observations, actions, rewards, terminals, timeouts, next_observations)

    if args.min_episode_length > 0:
        before = len(episodes)
        episodes = [ep for ep in episodes if ep["states"].shape[0] - 1 >= args.min_episode_length]
        dropped = before - len(episodes)
        if dropped:
            print(f"Dropped {dropped} episodes shorter than {args.min_episode_length} steps.")

    obs_dim = int(observations.shape[1])
    act_dim = int(actions.shape[1])
    total_transitions = sum(ep["states"].shape[0] - 1 for ep in episodes)

    print(f"  Episodes: {len(episodes)}")
    print(f"  Transitions: {total_transitions}")
    print(f"  obs_dim={obs_dim}  act_dim={act_dim}")
    returns = [float(ep["rewards"].sum()) for ep in episodes]
    print(f"  Return — mean={np.mean(returns):.1f}  std={np.std(returns):.1f}  min={np.min(returns):.1f}  max={np.max(returns):.1f}")

    # Convert to torch tensors
    torch_episodes = [
        {
            "states": torch.as_tensor(ep["states"]),
            "actions": torch.as_tensor(ep["actions"]),
            "rewards": torch.as_tensor(ep["rewards"]),
            "dones": torch.as_tensor(ep["dones"]),
        }
        for ep in episodes
    ]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "episodes": torch_episodes,
            "metadata": {
                "env_id": env_id,
                "num_episodes": len(torch_episodes),
                "total_transitions": total_transitions,
                "obs_dim": obs_dim,
                "act_dim": act_dim,
            },
        },
        output_path,
    )
    print(f"Saved -> {output_path}")


def _split_into_episodes(
    observations: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    terminals: np.ndarray,
    timeouts: np.ndarray,
    next_observations: np.ndarray,
) -> list[dict]:
    episodes: list[dict] = []
    start = 0
    N = len(observations)

    for i in range(N):
        is_end = terminals[i] or timeouts[i] or (i == N - 1)
        if not is_end:
            continue

        end = i + 1  # exclusive

        # states[0..T] where states[0]=obs[start], states[1..T]=next_obs[start..end-1]
        states = np.concatenate(
            [observations[start:start + 1], next_observations[start:end]], axis=0
        )  # [T+1, obs_dim]

        episodes.append({
            "states": states.astype(np.float32),
            "actions": actions[start:end].astype(np.float32),
            "rewards": rewards[start:end].astype(np.float32),
            # Only true terminations → done=1; timeouts → done=0 (value still valid)
            "dones": terminals[start:end].astype(np.float32),
        })
        start = end

    return episodes


def _load_hdf5(path: str) -> dict:
    try:
        import h5py
    except ImportError:
        raise SystemExit("h5py is required for HDF5 loading: pip install h5py")

    data: dict = {}
    with h5py.File(path, "r") as f:
        for key in ("observations", "actions", "rewards", "terminals", "timeouts", "next_observations"):
            if key in f:
                data[key] = f[key][:]
    return data


def _load_via_d4rl(env_id: str) -> dict:
    try:
        import d4rl  # noqa: F401 — registers envs
    except ImportError:
        raise SystemExit("d4rl not found. Install it or use --hdf5-path / --minari flags.")
    try:
        import gym as oai_gym
        env = oai_gym.make(env_id)
        dataset = env.get_dataset()
        env.close()
        return dataset
    except Exception as e:
        raise SystemExit(f"Failed to load D4RL dataset for '{env_id}': {e}")


def _load_via_minari(env_id: str) -> dict:
    try:
        import minari
    except ImportError:
        raise SystemExit(
            "Neither d4rl nor minari found. Install one, or pass --hdf5-path directly."
        )

    dataset = minari.load_dataset(env_id)
    observations, next_observations, actions, rewards, terminals, timeouts = [], [], [], [], [], []
    for ep in dataset.iterate_episodes():
        # ep.observations has shape [T+1, obs_dim] — includes initial and terminal obs
        observations.append(ep.observations[:-1])       # [T, obs_dim]
        next_observations.append(ep.observations[1:])   # [T, obs_dim]
        actions.append(ep.actions)
        rewards.append(ep.rewards)
        terminals.append(ep.terminations)
        timeouts.append(ep.truncations)

    return {
        "observations": np.concatenate(observations, axis=0),
        "next_observations": np.concatenate(next_observations, axis=0),
        "actions": np.concatenate(actions, axis=0),
        "rewards": np.concatenate(rewards, axis=0),
        "terminals": np.concatenate(terminals, axis=0),
        "timeouts": np.concatenate(timeouts, axis=0),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a D4RL / minari offline dataset to the DiPA-WM episode format.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--env-id", help="Environment ID (e.g. hopper-medium-v2 for d4rl).")
    source.add_argument("--hdf5-path", help="Path to a D4RL HDF5 file.")
    parser.add_argument("--use-minari", action="store_true", help="Load via minari instead of d4rl (requires minari package).")
    parser.add_argument("--output", required=True, help="Output path for the converted .pt file.")
    parser.add_argument(
        "--min-episode-length",
        type=int,
        default=2,
        help="Drop episodes shorter than this many steps (default: 2).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
