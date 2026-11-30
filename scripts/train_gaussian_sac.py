"""Diagnostic: train Gaussian policy on real environment via standard SAC.

No world model. Use this to confirm the policy architecture and environment
interaction are correct before tackling Stage 1 world-model training.

Expected: mean_return should reach ~3000+ on Hopper-v5 within ~300k steps.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from dipawm.config import GaussianSACConfig
from dipawm.trainers import run_gaussian_direct_sac


def main() -> None:
    args = parse_args()
    config = GaussianSACConfig(
        experiment_name=args.experiment_name,
        env_id=args.env_id,
        seed=args.seed,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        alpha_lr=args.alpha_lr,
        target_entropy=args.target_entropy,
        tau=args.tau,
        gamma=args.gamma,
        replay_buffer_capacity=args.replay_buffer_capacity,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        train_steps=args.train_steps,
        log_every=args.log_every,
        device=args.device,
        artifact_root=Path(args.artifact_root),
        output_root=Path(args.output_root),
    )
    run_gaussian_direct_sac(config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnostic: standard SAC on Gaussian policy, real env only, no world model."
    )
    parser.add_argument("--env-id",                    required=True)
    parser.add_argument("--experiment-name",           default="gaussian_sac")
    parser.add_argument("--seed",                      type=int,   default=0)
    parser.add_argument("--hidden-dim",                type=int,   default=256)
    parser.add_argument("--num-layers",                type=int,   default=3)
    parser.add_argument("--actor-lr",                  type=float, default=3e-4)
    parser.add_argument("--critic-lr",                 type=float, default=3e-4)
    parser.add_argument("--alpha-lr",                  type=float, default=3e-4)
    parser.add_argument("--target-entropy",            type=float, default=None)
    parser.add_argument("--tau",                       type=float, default=0.005)
    parser.add_argument("--gamma",                     type=float, default=0.99)
    parser.add_argument("--replay-buffer-capacity",    type=int,   default=1_000_000)
    parser.add_argument("--batch-size",                type=int,   default=256)
    parser.add_argument("--warmup-steps",              type=int,   default=1_000)
    parser.add_argument("--train-steps",               type=int,   default=300_000)
    parser.add_argument("--log-every",                 type=int,   default=1_000)
    parser.add_argument("--device",                    default="cuda")
    parser.add_argument("--artifact-root",             default="artifacts")
    parser.add_argument("--output-root",               default="runs")
    return parser.parse_args()


if __name__ == "__main__":
    main()
