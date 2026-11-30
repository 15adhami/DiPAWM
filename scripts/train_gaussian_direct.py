"""Diagnostic: train Gaussian policy directly on the environment via standard PPO.

No world model.  Run this to isolate whether Stage 1 instability is caused by
the world-model proxy or by something in the policy / optimizer setup itself.
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from dipawm.config import GaussianDirectPGConfig
from dipawm.trainers import run_gaussian_direct_pg


def main() -> None:
    args = parse_args()

    config = GaussianDirectPGConfig(
        init_world_model_checkpoint=Path(args.init_world_model_checkpoint),
        init_gaussian_policy_checkpoint=Path(args.init_gaussian_policy_checkpoint),
    )

    overrides: dict = {}
    for field in (
        "experiment_name", "env_id", "seed",
        "train_steps", "n_steps",
        "actor_learning_rate", "value_learning_rate",
        "discount", "gae_lambda", "ppo_clip_eps", "ppo_epochs", "minibatch_size",
        "entropy_coef", "log_every", "device",
    ):
        val = getattr(args, field)
        if val is not None:
            overrides[field] = val
    if args.output_root is not None:
        overrides["output_root"] = Path(args.output_root)
    if args.artifact_root is not None:
        overrides["artifact_root"] = Path(args.artifact_root)

    config = dataclasses.replace(config, **overrides)
    run_gaussian_direct_pg(config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnostic: standard PPO on Gaussian policy, real env only, no world model.\n"
                    "Hyperparameter defaults come from GaussianDirectPGConfig.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--init-world-model-checkpoint", required=True)
    parser.add_argument("--init-gaussian-policy-checkpoint", required=True)

    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--env-id", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train-steps", type=int, default=None)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--actor-learning-rate", type=float, default=None)
    parser.add_argument("--value-learning-rate", type=float, default=None)
    parser.add_argument("--discount", type=float, default=None)
    parser.add_argument("--gae-lambda", type=float, default=None)
    parser.add_argument("--ppo-clip-eps", type=float, default=None)
    parser.add_argument("--ppo-epochs", type=int, default=None)
    parser.add_argument("--minibatch-size", type=int, default=None)
    parser.add_argument("--entropy-coef", type=float, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--artifact-root", default=None)
    parser.add_argument("--output-root", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main()
