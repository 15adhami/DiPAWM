"""Baseline: train SB3 SAC on Hopper for comparison with our implementation."""
from __future__ import annotations

import argparse
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback

from dipawm.utils import resolve_device


def main() -> None:
    args = parse_args()

    model = SAC(
        "MlpPolicy",
        args.env_id,
        verbose=1,
        seed=args.seed,
        device=resolve_device(args.device),
        tensorboard_log=args.output_root,
    )
    model.learn(total_timesteps=args.train_steps, tb_log_name="sb3_sac")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id",       default="Hopper-v5")
    parser.add_argument("--seed",         type=int, default=0)
    parser.add_argument("--train-steps",  type=int, default=300_000)
    parser.add_argument("--device",       default="cuda")
    parser.add_argument("--output-root",  default="runs")
    return parser.parse_args()


if __name__ == "__main__":
    main()
