from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from dipawm.config import DiffusionPretrainConfig
from dipawm.trainers import run_diffusion_pretraining


def main() -> None:
    args = parse_args()

    if bool(args.stage1_world_model_checkpoint) == bool(args.init_world_model_checkpoint):
        raise SystemExit(
            "Provide exactly one of --stage1-world-model-checkpoint (normal pipeline) or "
            "--init-world-model-checkpoint (Stage 0, ablates Stage 1)."
        )

    config = DiffusionPretrainConfig(
        stage1_world_model_checkpoint=Path(args.stage1_world_model_checkpoint) if args.stage1_world_model_checkpoint else None,
        init_world_model_checkpoint=Path(args.init_world_model_checkpoint) if args.init_world_model_checkpoint else None,
        stage1_replay_path=Path(args.stage1_replay_path) if args.stage1_replay_path else None,
        dataset_path=Path(args.dataset_path) if args.dataset_path else None,
    )

    overrides: dict = {}
    for field in (
        "experiment_name", "env_id", "seed", "dataset_id",
        "context_length", "prediction_horizon", "hidden_dim", "depth", "num_heads",
        "batch_size", "train_steps", "learning_rate", "flow_matching_type", "checkpoint_every", "device",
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
    run_diffusion_pretraining(config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline diffusion/flow policy pretraining on frozen Stage 1 context.\n"
                    "Hyperparameter defaults come from DiffusionPretrainConfig.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--stage1-world-model-checkpoint", default=None)
    parser.add_argument(
        "--init-world-model-checkpoint",
        default=None,
        help="Stage 0 checkpoint, used directly in place of a Stage 1 checkpoint to ablate Stage 1.",
    )
    parser.add_argument(
        "--stage1-replay-path",
        default=None,
        help="Stage 1's saved replay buffer (preferred replay bootstrap — continues Stage 1's "
             "online collection). Mutually exclusive with --dataset-path.",
    )
    parser.add_argument(
        "--dataset-path",
        default=None,
        help="Offline dataset used only as a cold-start replay bootstrap for the Stage-1-ablation "
             "path (no Stage 1 replay buffer to inherit). Mutually exclusive with --stage1-replay-path.",
    )

    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--env-id", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--prediction-horizon", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--train-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--flow-matching-type", default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None,
                        help="Save a resume checkpoint every N steps (0 = off).")
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Mid-run or final diffusion pretrain checkpoint to continue from. --train-steps is the "
             "total, and the optimizer settings must match the saved run.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--artifact-root", default=None)
    parser.add_argument("--output-root", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main()
