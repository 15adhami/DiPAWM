from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from dipawm.config import Stage1Config
from dipawm.trainers import run_stage1

_DEFAULTS = Stage1Config.__dataclass_fields__


def main() -> None:
    args = parse_args()

    config = Stage1Config(
        init_world_model_checkpoint=Path(args.init_world_model_checkpoint) if args.init_world_model_checkpoint is not None else None,
    )

    # Optional fields — only override the dataclass default when the user
    # explicitly passed a flag.  None means "user did not specify; keep default."
    overrides: dict = {}
    if args.init_gaussian_policy_checkpoint is not None:
        overrides["init_gaussian_policy_checkpoint"] = Path(args.init_gaussian_policy_checkpoint)
    if args.resume_from_checkpoint is not None:
        overrides["resume_from_checkpoint"] = Path(args.resume_from_checkpoint)
    for field in (
        "experiment_name", "env_id", "seed", "dataset_id",
        "context_length", "prediction_horizon", "hidden_dim",
        "batch_size", "train_steps",
        "world_model_learning_rate", "actor_learning_rate", "value_learning_rate",
        "context_encoder_lr_scale",
        "imagination_horizon", "imagination_batch_size", "imagination_sampling_schedule",
        "discount", "lambda_return", "entropy_coef", "reward_loss_weight",
        "log_every",
        "env_steps_per_train_step", "replay_buffer_capacity", "warmup_transitions", "warmup_wm_steps",
        "wm_ema_tau", "grad_clip_norm", "value_target_tau", "return_range_min_scale",
        "flow_loss_weight",
        "continuation_loss_weight", "continuation_continue_loss_weight", "continuation_terminal_loss_weight",
        "recent_returns_window",
        "deterministic_collection",
        "checkpoint_every", "device",
    ):
        val = getattr(args, field)
        if val is not None:
            overrides[field] = val

    config = dataclasses.replace(config, **overrides)
    run_stage1(config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 1 world-model warmup with imagined Gaussian actor-critic.\n"
                    "Hyperparameter defaults come from Stage1Config. Only pass flags to override them.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Required
    parser.add_argument("--init-world-model-checkpoint", default=None,
                        help="Path to a Stage 0 checkpoint. Omit to train from scratch.")

    # Identity / infra — sensible non-None defaults are fine here
    parser.add_argument("--init-gaussian-policy-checkpoint", default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--env-id", default=None)
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)

    # Hyperparameters — all None so the dataclass default wins unless explicitly set
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--prediction-horizon", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--train-steps", type=int, default=None)
    parser.add_argument("--world-model-learning-rate", type=float, default=None)
    parser.add_argument("--actor-learning-rate", type=float, default=None)
    parser.add_argument("--value-learning-rate", type=float, default=None)
    parser.add_argument("--context-encoder-lr-scale", type=float, default=None)
    parser.add_argument("--imagination-horizon", type=int, default=None)
    parser.add_argument("--imagination-batch-size", type=int, default=None)
    parser.add_argument("--imagination-sampling-schedule", type=float, nargs="+", default=None)
    parser.add_argument("--discount", type=float, default=None)
    parser.add_argument("--lambda-return", type=float, default=None)
    parser.add_argument("--entropy-coef", type=float, default=None)
    parser.add_argument("--reward-loss-weight", type=float, default=None,
                        help="Weight for reward loss vs state flow loss.")
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--env-steps-per-train-step", type=int, default=None)
    parser.add_argument("--replay-buffer-capacity", type=int, default=None)
    parser.add_argument("--warmup-transitions", type=int, default=None)
    parser.add_argument("--warmup-wm-steps", type=int, default=None)
    parser.add_argument("--wm-ema-tau", type=float, default=None)
    parser.add_argument("--grad-clip-norm", type=float, default=None)
    parser.add_argument("--value-target-tau", type=float, default=None)
    parser.add_argument("--return-range-min-scale", type=float, default=None)
    parser.add_argument("--flow-loss-weight", type=float, default=None)
    parser.add_argument("--continuation-loss-weight", type=float, default=None)
    parser.add_argument("--continuation-continue-loss-weight", type=float, default=None)
    parser.add_argument("--continuation-terminal-loss-weight", type=float, default=None)
    parser.add_argument("--recent-returns-window", type=int, default=None)
    parser.add_argument("--deterministic-collection", action="store_true", default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main()
