"""Render the best episode from a DiPA-WM .pt dataset and save it as an MP4.

Usage:
  python scripts/render_episode.py \
      --dataset-path data/hopper-medium-v0.pt \
      --env-id Hopper-v5 \
      --output hopper_episode.mp4

Requirements:
  pip install imageio[ffmpeg]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    args = parse_args()

    try:
        import imageio
    except ImportError:
        raise SystemExit("imageio not found: pip install imageio[ffmpeg]")

    import gymnasium as gym

    print(f"Loading dataset: {args.dataset_path}")
    data = torch.load(args.dataset_path, map_location="cpu", weights_only=False)
    episodes = data["episodes"]

    returns = [float(ep["rewards"].sum()) for ep in episodes]
    best_idx = int(np.argmax(returns))
    best_ep = episodes[best_idx]
    actions = best_ep["actions"].numpy()
    print(
        f"  {len(episodes)} episodes — best #{best_idx} "
        f"return={returns[best_idx]:.1f}  length={len(actions)} steps"
    )

    print(f"Rendering in: {args.env_id}")
    env = gym.make(args.env_id, render_mode="rgb_array")
    env.reset(seed=args.seed)

    states = best_ep["states"].numpy()  # [T+1, obs_dim] — stored observations

    # Force-set physics state from stored observations instead of stepping with
    # stored actions.  This avoids physics mismatch between the recording env
    # version (e.g. Hopper-v2) and the render env (e.g. Hopper-v5), so the
    # full episode renders rather than terminating early.
    #
    # MuJoCo locomotion obs structures differ by env family:
    #   1D locomotion (Hopper, Walker2d, HalfCheetah):
    #       obs = qpos[1:] + qvel  (excludes x only)
    #   2D locomotion (Ant, Humanoid):
    #       obs = qpos[2:] + qvel + [extra computed features...]  (excludes x and y)
    # We detect which case applies from obs_dim vs nq/nv, then reconstruct
    # qpos/qvel accordingly.
    nq = env.unwrapped.model.nq
    nv = env.unwrapped.model.nv
    dt = env.unwrapped.dt
    obs_dim = states.shape[1]

    if obs_dim == (nq - 1) + nv:
        n_excluded = 1  # 1D: only x excluded (Hopper, Walker2d, HalfCheetah)
    elif obs_dim >= (nq - 2) + nv:
        n_excluded = 2  # 2D: x and y excluded (Ant, Humanoid)
    else:
        raise SystemExit(
            f"Cannot infer obs->qpos mapping: obs_dim={obs_dim}, nq={nq}, nv={nv}. "
            "Pass --action-replay to fall back to action stepping."
        )

    root_pos = np.zeros(n_excluded)  # accumulate excluded root position(s)

    frames: list[np.ndarray] = []
    for obs in states:
        qpos = np.concatenate([root_pos, obs[: nq - n_excluded]])
        qvel = obs[nq - n_excluded : nq - n_excluded + nv]
        env.unwrapped.set_state(qpos, qvel)
        frames.append(env.render())
        root_pos = root_pos + qvel[:n_excluded] * dt

    env.close()

    output = args.output
    print(f"Saving {len(frames)} frames -> {output}")
    imageio.mimwrite(output, frames, fps=args.fps, codec="libx264", quality=8)
    print("Done.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-path", required=True, help="Path to a DiPA-WM .pt dataset file")
    parser.add_argument("--env-id", required=True, help="Gymnasium env ID for rendering (e.g. Hopper-v5)")
    parser.add_argument("--output", default="episode.mp4", help="Output MP4 path (default: episode.mp4)")
    parser.add_argument("--fps", type=int, default=60, help="Video frame rate (default: 60; use 125 for real-time Hopper speed)")
    parser.add_argument("--seed", type=int, default=0, help="Env reset seed (default: 0)")
    return parser.parse_args()


if __name__ == "__main__":
    main()
