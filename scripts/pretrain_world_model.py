from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from dipawm.config import Stage0Config
from dipawm.trainers import run_stage0


def main() -> None:
    args = parse_args()

    config = Stage0Config(dataset_path=Path(args.dataset_path))

    overrides: dict = {}
    for field in (
        "experiment_name", "env_id", "seed", "dataset_id",
        "context_length", "prediction_horizon", "hidden_dim",
        "encoder_depth", "encoder_num_heads", "adapter_depth", "adapter_num_heads",
        "batch_size", "train_steps", "learning_rate", "reward_loss_weight",
        "wm_ema_tau", "grad_clip_norm", "log_every", "checkpoint_every", "device",
    ):
        val = getattr(args, field)
        if val is not None:
            overrides[field] = val
    if args.resume_from_checkpoint is not None:
        overrides["resume_from_checkpoint"] = Path(args.resume_from_checkpoint)
    if args.output_root is not None:
        overrides["output_root"] = Path(args.output_root)
    if args.artifact_root is not None:
        overrides["artifact_root"] = Path(args.artifact_root)

    config = dataclasses.replace(config, **overrides)
    run_stage0(config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 0 offline world-model pretraining.\n"
                    "Hyperparameter defaults come from Stage0Config. Only pass flags to override them.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-path", required=True)

    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--env-id", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--prediction-horizon", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--encoder-depth", type=int, default=None)
    parser.add_argument("--encoder-num-heads", type=int, default=None)
    parser.add_argument("--adapter-depth", type=int, default=None)
    parser.add_argument("--adapter-num-heads", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--train-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--reward-loss-weight", type=float, default=None)
    parser.add_argument("--wm-ema-tau", type=float, default=None)
    parser.add_argument("--grad-clip-norm", type=float, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--artifact-root", default=None)
    parser.add_argument("--output-root", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main()
