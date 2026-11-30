from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from dipawm.config import BaselineFpoConfig
from dipawm.trainers import run_baseline_fpo


def main() -> None:
    args = parse_args()

    config = BaselineFpoConfig(
        dataset_path=Path(args.dataset_path),
        dataset_id=args.dataset_id if args.dataset_id else Path(args.dataset_path).stem,
    )

    overrides: dict = {}
    for field in (
        "experiment_name", "env_id", "seed",
        "hidden_dim", "depth", "num_heads",
        "train_steps", "policy_learning_rate", "value_learning_rate",
        "action_horizon", "fpo_samples", "fpo_clipping_epsilon",
        "num_policy_flow_steps", "episodes_per_step", "gamma", "device",
    ):
        val = getattr(args, field)
        if val is not None:
            overrides[field] = val
    if args.output_root is not None:
        overrides["output_root"] = Path(args.output_root)
    if args.artifact_root is not None:
        overrides["artifact_root"] = Path(args.artifact_root)

    config = dataclasses.replace(config, **overrides)
    run_baseline_fpo(config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train direct FPO baseline on the real environment (no world model).\n"
                    "Hyperparameter defaults come from BaselineFpoConfig.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-path", required=True)

    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--env-id", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--train-steps", type=int, default=None)
    parser.add_argument("--policy-learning-rate", type=float, default=None)
    parser.add_argument("--value-learning-rate", type=float, default=None)
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument("--fpo-samples", type=int, default=None)
    parser.add_argument("--fpo-clipping-epsilon", type=float, default=None)
    parser.add_argument("--num-policy-flow-steps", type=int, default=None)
    parser.add_argument("--episodes-per-step", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--artifact-root", default=None)
    parser.add_argument("--output-root", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main()
