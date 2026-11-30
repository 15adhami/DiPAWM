from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from dipawm.config import BaselineDsrlConfig
from dipawm.trainers import run_baseline_dsrl


def main() -> None:
    args = parse_args()

    config = BaselineDsrlConfig(
        dataset_path=Path(args.dataset_path),
        dataset_id=args.dataset_id if args.dataset_id else Path(args.dataset_path).stem,
    )

    overrides: dict = {}
    for field in (
        "experiment_name", "env_id", "seed",
        "policy_hidden_dim", "policy_depth", "policy_num_heads",
        "actor_hidden_dim", "actor_num_layers", "critic_hidden_dim", "critic_num_layers",
        "action_magnitude", "actor_lr", "critic_lr", "alpha_lr", "tau", "gamma",
        "action_horizon", "num_policy_flow_steps",
        "replay_buffer_capacity", "batch_size", "warmup_steps", "train_steps",
        "collect_every", "log_every", "save_every", "device",
    ):
        val = getattr(args, field)
        if val is not None:
            overrides[field] = val
    if args.output_root is not None:
        overrides["output_root"] = Path(args.output_root)
    if args.artifact_root is not None:
        overrides["artifact_root"] = Path(args.artifact_root)

    config = dataclasses.replace(config, **overrides)
    run_baseline_dsrl(config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train direct DSRL baseline on the real environment (no world model).\n"
                    "Hyperparameter defaults come from BaselineDsrlConfig.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-path", required=True)

    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--env-id", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--policy-hidden-dim", type=int, default=None)
    parser.add_argument("--policy-depth", type=int, default=None)
    parser.add_argument("--policy-num-heads", type=int, default=None)
    parser.add_argument("--actor-hidden-dim", type=int, default=None)
    parser.add_argument("--actor-num-layers", type=int, default=None)
    parser.add_argument("--critic-hidden-dim", type=int, default=None)
    parser.add_argument("--critic-num-layers", type=int, default=None)
    parser.add_argument("--action-magnitude", type=float, default=None)
    parser.add_argument("--actor-lr", type=float, default=None)
    parser.add_argument("--critic-lr", type=float, default=None)
    parser.add_argument("--alpha-lr", type=float, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument("--num-policy-flow-steps", type=int, default=None)
    parser.add_argument("--replay-buffer-capacity", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--train-steps", type=int, default=None)
    parser.add_argument("--collect-every", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--artifact-root", default=None)
    parser.add_argument("--output-root", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main()
