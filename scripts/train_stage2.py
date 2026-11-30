from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from dipawm.config import Stage2Config
from dipawm.trainers import run_stage2_fpo


def main() -> None:
    args = parse_args()

    if bool(args.stage1_world_model_checkpoint) == bool(args.stage0_world_model_checkpoint):
        raise SystemExit(
            "Provide exactly one of --stage1-world-model-checkpoint (normal pipeline) or "
            "--stage0-world-model-checkpoint (Stage 0, ablates Stage 1)."
        )

    config = Stage2Config(
        stage1_world_model_checkpoint=Path(args.stage1_world_model_checkpoint) if args.stage1_world_model_checkpoint else None,
        stage0_world_model_checkpoint=Path(args.stage0_world_model_checkpoint) if args.stage0_world_model_checkpoint else None,
        diffusion_pretrain_checkpoint=Path(args.diffusion_pretrain_checkpoint) if args.diffusion_pretrain_checkpoint else None,
        stage1_replay_path=Path(args.stage1_replay_path) if args.stage1_replay_path else None,
        dataset_path=Path(args.dataset_path) if args.dataset_path else None,
        policy_optimizer_backend="fpo",
    )

    overrides: dict = {}
    for field in (
        "experiment_name", "env_id", "seed", "dataset_id",
        "context_length", "prediction_horizon", "hidden_dim", "policy_depth", "policy_num_heads",
        "batch_size", "train_steps", "replay_buffer_capacity",
        "world_model_learning_rate", "context_encoder_lr_scale", "policy_learning_rate", "value_learning_rate",
        "chunk_size", "imagination_chunks", "imagination_batch_size",
        "imagination_sampling_schedule", "num_policy_flow_steps",
        "reward_loss_weight", "lambda_return",
        "fpo_samples", "fpo_clipping_epsilon",
        "real_chunks_per_train_step", "wm_train_ratio",
        "actor_train_ratio", "actor_minibatch_size",
        "deterministic_collection", "device",
        "warmup_transitions", "warmup_wm_steps", "dense_value_loss_weight",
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
    run_stage2_fpo(config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2 FPO training in the world model.\n"
                    "Hyperparameter defaults come from Stage2Config.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--stage1-world-model-checkpoint", default=None)
    parser.add_argument(
        "--stage0-world-model-checkpoint",
        default=None,
        help="Stage 0 checkpoint, used directly in place of a Stage 1 checkpoint to ablate Stage 1.",
    )
    parser.add_argument(
        "--diffusion-pretrain-checkpoint",
        default=None,
        help="Diffusion Pretrain checkpoint to warm-start the flow policy from. "
             "Omit to start Stage 2 from a randomly-initialized flow policy (FPO-style, ablates BC pretraining).",
    )
    parser.add_argument(
        "--stage1-replay-path",
        default=None,
        help="Stage 1's saved replay buffer (preferred replay bootstrap — continues Stage 1's "
             "online collection, same as Stage 1 itself continuing Stage 0). Mutually exclusive "
             "with --dataset-path.",
    )
    parser.add_argument(
        "--dataset-path",
        default=None,
        help="Offline dataset used only as a cold-start replay bootstrap for the Stage-1-ablation "
             "path (Stage 0 -> Diffusion Pretrain -> Stage 2, no Stage 1 replay buffer to inherit). "
             "Mutually exclusive with --stage1-replay-path.",
    )

    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--env-id", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--prediction-horizon", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--policy-depth", type=int, default=None)
    parser.add_argument("--policy-num-heads", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--train-steps", type=int, default=None)
    parser.add_argument(
        "--replay-buffer-capacity",
        type=int,
        default=None,
        help="Max transitions held in the replay buffer (oldest episodes evicted beyond this). "
             "Mirrors Stage 1's replay_buffer_capacity.",
    )
    parser.add_argument("--world-model-learning-rate", type=float, default=None)
    parser.add_argument(
        "--context-encoder-lr-scale",
        type=float,
        default=None,
        help="Context-encoder training ablation. 0.0 (default) keeps the encoder frozen after "
             "Stage 1, matching the framework's stationary-conditioning hypothesis. A value > 0.0 "
             "trains the encoder jointly with the dynamics adapter at "
             "world_model_learning_rate * this scale, mirroring Stage 1's context_encoder_lr_scale.",
    )
    parser.add_argument("--policy-learning-rate", type=float, default=None)
    parser.add_argument("--value-learning-rate", type=float, default=None)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Atomic unit of raw env/WM steps per diffusion-policy inference call — governs "
             "real-env collection chunk size and the imagination macro-step size.",
    )
    parser.add_argument(
        "--imagination-chunks",
        type=int,
        default=None,
        help="Number of macro-steps (diffusion-policy calls) per imagined rollout. Raw "
             "imagination horizon in WM steps is imagination_chunks * chunk_size.",
    )
    parser.add_argument("--imagination-batch-size", type=int, default=None)
    parser.add_argument("--imagination-sampling-schedule", type=float, nargs="+", default=None)
    parser.add_argument("--num-policy-flow-steps", type=int, default=None)
    parser.add_argument("--reward-loss-weight", type=float, default=None)
    parser.add_argument("--lambda-return", type=float, default=None)
    parser.add_argument("--fpo-samples", type=int, default=None)
    parser.add_argument("--fpo-clipping-epsilon", type=float, default=None)
    parser.add_argument(
        "--real-chunks-per-train-step",
        type=int,
        default=None,
        help="Diffusion-policy action chunks (each chunk_size long) collected from the real "
             "environment per training step. Online collection is always on in Stage 2, mirroring "
             "Stage 1's env_steps_per_train_step; this only controls the cadence.",
    )
    parser.add_argument(
        "--wm-train-ratio",
        type=float,
        default=None,
        help="World-model gradient steps per real env step collected this outer step "
             "(Dreamer train_ratio-style). wm_updates_per_step is derived from this. "
             "1.0 matches DreamerV3's dmc_proprio ratio.",
    )
    parser.add_argument(
        "--actor-train-ratio",
        type=float,
        default=None,
        help="Total actor gradient steps (summed across all epochs/minibatches) per real env "
             "step collected this outer step. actor_epochs is derived from this together with "
             "the imagined buffer size and actor_minibatch_size. 1.0 matches DreamerV3's "
             "dmc_proprio ratio.",
    )
    parser.add_argument(
        "--actor-minibatch-size",
        type=int,
        default=None,
        help="Minibatch size used when looping actor_epochs passes over the imagined rollout "
             "buffer.",
    )
    parser.add_argument("--deterministic-collection", action="store_true", default=None)
    parser.add_argument(
        "--warmup-transitions",
        type=int,
        default=None,
        help="Online transitions to collect with the current diffusion policy before "
             "training begins. Mirrors Stage 1's warmup_transitions.",
    )
    parser.add_argument(
        "--warmup-wm-steps",
        type=int,
        default=None,
        help="WM-only gradient steps on the replay buffer before the joint loop starts. "
             "Mirrors Stage 1's warmup_wm_steps. Set to 0 to skip.",
    )
    parser.add_argument(
        "--dense-value-loss-weight",
        type=float,
        default=None,
        help="Weight of the auxiliary dense (per-primitive-step) value-regression loss, added "
             "on top of the macro-step-level lambda-return value loss. Set to 0.0 to disable and "
             "recover the prior macro-step-only value training.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Stage 2 checkpoint to continue training from; its _replay.pt file must be in the same folder. "
             "Pass the world-model checkpoint and replay-source flags as for the original run.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--artifact-root", default=None)
    parser.add_argument("--output-root", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main()
