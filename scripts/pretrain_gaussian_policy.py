from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from dipawm.config import Stage0GaussianWarmstartConfig
from dipawm.trainers import run_stage0_warmstart


def main() -> None:
    args = parse_args()

    config = Stage0GaussianWarmstartConfig(
        dataset_path=Path(args.dataset_path),
        init_world_model_checkpoint=Path(args.init_world_model_checkpoint),
    )

    overrides: dict = {}
    for field in (
        "experiment_name", "env_id", "seed", "dataset_id",
        "context_length", "hidden_dim", "batch_size",
        "train_steps", "learning_rate", "log_every", "save_every", "eval_episodes",
        "value_train_steps", "value_learning_rate", "value_discount", "device",
    ):
        val = getattr(args, field)
        if val is not None:
            overrides[field] = val
    if args.output_root is not None:
        overrides["output_root"] = Path(args.output_root)
    if args.artifact_root is not None:
        overrides["artifact_root"] = Path(args.artifact_root)

    config = dataclasses.replace(config, **overrides)
    run_stage0_warmstart(config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 0b: behaviour-clone a Gaussian policy on offline data.\n"
                    "Hyperparameter defaults come from Stage0GaussianWarmstartConfig.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--init-world-model-checkpoint", required=True)

    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--env-id", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--train-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--value-train-steps", type=int, default=None)
    parser.add_argument("--value-learning-rate", type=float, default=None)
    parser.add_argument("--value-discount", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--artifact-root", default=None)
    parser.add_argument("--output-root", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main()
