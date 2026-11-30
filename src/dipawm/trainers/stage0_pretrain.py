from __future__ import annotations

import copy
import os
import platform
from dataclasses import fields

# Dynamo has been unreliable on Windows dev machines (see CompositeOptimizer's
# docstring); keep it forcibly disabled there, but let it run on Linux so
# maybe_compile() below is actually effective.
if platform.system() != "Linux":
    os.environ.setdefault("TORCH_DISABLE_DYNAMO", "1")

import torch
from torch.utils.tensorboard import SummaryWriter

from dipawm.config import Stage0Config
from dipawm.data import (
    EpisodeReplayBuffer,
    load_offline_episodes,
    replay_window_to_world_model_batch,
)
from dipawm.data.normalization import Normalization
from dipawm.data.schemas import WorldModelBatch
from dipawm.objectives import MeanFlowLossConfig, MeanFlowWorldModelLoss
from dipawm.utils import CheckpointManifest, create_adamw, maybe_compile, resolve_device, seed_everything, utc_timestamp
from dipawm.utils.artifacts import build_stage0_models_from_config, load_torch_artifact

from .stage0 import Stage0Trainer


def run_stage0(config: Stage0Config) -> None:
    if config.dataset_path is None:
        raise ValueError("Stage 0 requires a dataset_path.")

    seed_everything(config.seed)
    device = resolve_device(config.device)

    episodes = load_offline_episodes(config.dataset_path)
    if not episodes:
        raise ValueError("Offline dataset is empty.")

    obs_dim = episodes[0].states.shape[-1]
    act_dim = episodes[0].actions.shape[-1]
    normalization = Normalization()
    replay = EpisodeReplayBuffer(
        context_length=config.context_length,
        prediction_horizon=config.prediction_horizon,
    )
    for episode in episodes:
        replay.add_episode(
            states=episode.states,
            actions=episode.actions,
            rewards=episode.rewards,
            dones=episode.dones,
        )

    context_encoder, dynamics_adapter = build_stage0_models_from_config(config, obs_dim=obs_dim, act_dim=act_dim)
    context_encoder = context_encoder.to(device)
    dynamics_adapter = dynamics_adapter.to(device)
    dynamics_adapter_ema = copy.deepcopy(dynamics_adapter)
    dynamics_adapter_ema.eval()
    for p in dynamics_adapter_ema.parameters():
        p.requires_grad_(False)
    context_encoder = maybe_compile(context_encoder)
    dynamics_adapter = maybe_compile(dynamics_adapter)
    dynamics_adapter_ema = maybe_compile(dynamics_adapter_ema)
    objective = MeanFlowWorldModelLoss(MeanFlowLossConfig(
        path_type=config.flow_path_type,
        weighting=config.flow_weighting,
        time_sampler=config.flow_time_sampler,
        time_mu=config.flow_time_mu,
        time_sigma=config.flow_time_sigma,
        ratio_r_not_equal_t=config.flow_ratio_r_not_equal_t,
        adaptive_p=config.flow_adaptive_p,
        flow_loss_weight=config.flow_loss_weight,
        reward_loss_weight=config.reward_loss_weight,
        continuation_loss_weight=config.continuation_loss_weight,
        reward_num_bins=config.reward_num_bins,
        reward_label_smoothing=config.reward_label_smoothing,
        dudt_method=config.flow_dudt_method,
    ))
    optimizer = create_adamw(
        list(context_encoder.parameters()) + list(dynamics_adapter.parameters()),
        lr=config.learning_rate,
        beta1=config.adam_beta1,
        beta2=config.adam_beta2,
        weight_decay=config.adam_weight_decay,
        eps=config.adam_eps,
    )
    trainer = Stage0Trainer(
        context_encoder=context_encoder,
        dynamics_adapter=dynamics_adapter,
        optimizer=optimizer,
        objective=objective,
        dynamics_adapter_ema=dynamics_adapter_ema,
        ema_tau=config.wm_ema_tau,
        grad_clip_norm=config.grad_clip_norm,
    )

    start_step = 0
    if config.resume_from_checkpoint is not None:
        ckpt = load_torch_artifact(config.resume_from_checkpoint)
        context_encoder.load_state_dict(ckpt["context_encoder"])
        dynamics_adapter.load_state_dict(ckpt["dynamics_adapter"])
        dynamics_adapter_ema.load_state_dict(ckpt["dynamics_adapter_ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        print(f"Resumed from checkpoint at step {start_step}: {config.resume_from_checkpoint}")

    log_dir = config.output_root / config.experiment_name / f"seed{config.seed}"
    resume_ckpt_dir = log_dir / "resume_checkpoints"
    if config.checkpoint_every > 0:
        resume_ckpt_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))
    last_metrics: dict[str, float] = {}
    import time as _time
    t_start = _time.monotonic()
    try:
        for step in range(start_step, config.train_steps):
            window = replay.sample_window(batch_size=config.batch_size)
            batch = replay_window_to_world_model_batch(window, normalization=normalization)
            batch = move_world_model_batch_to_device(batch, device)
            last_metrics = trainer.train_step(batch)
            steps_done = step + 1
            if steps_done % config.log_every == 0 or step == 0:
                elapsed = _time.monotonic() - t_start
                # Rate of this run only: steps restored from a checkpoint took no time here.
                sps = (steps_done - start_step) / elapsed if elapsed > 0 else 0.0
                remaining = (config.train_steps - steps_done) / sps if sps > 0 else 0.0
                eta_min = remaining / 60
                n_term = int(last_metrics["n_terminal"])
                t_recall = last_metrics["terminal_recall"]
                fp_rate = last_metrics["false_term_rate"]
                mean_logit = last_metrics["mean_cont_logit"]
                recall_str = f"{t_recall:.2f}" if n_term > 0 else "n/a"
                w_flow = config.flow_loss_weight * last_metrics["flow_loss"]
                w_rew  = config.reward_loss_weight * last_metrics["reward_loss"]
                w_cont = config.continuation_loss_weight * last_metrics["continuation_loss"]
                dyn_blocks_norm = last_metrics.get("dyn_blocks_norm", float("nan"))
                print(
                    f"step={steps_done}/{config.train_steps} "
                    f"loss={last_metrics['loss']:.4f} "
                    f"flow={last_metrics['flow_loss']:.4f}(raw={last_metrics['flow_loss_raw']:.2f}) "
                    f"rew={last_metrics['reward_loss']:.4f}(pred={last_metrics['mean_pred_reward']:.3f} tgt={last_metrics['mean_target_reward']:.3f}) "
                    f"cont={last_metrics['continuation_loss']:.4f} "
                    f"n_term={n_term} recall={recall_str} fp={fp_rate:.3f} logit={mean_logit:.2f} "
                    f"dudt_max={last_metrics['dudt_abs_max']:.2f} corr={last_metrics['correction_rms']:.2f} "
                    f"dyn={last_metrics['dyn_pnorm']:.1f} blocks={dyn_blocks_norm:.1f} "
                    f"sps={sps:.1f} eta={eta_min:.0f}m"
                )
                writer.add_scalar("train/loss", last_metrics["loss"], steps_done)
                writer.add_scalar("train/flow_loss", last_metrics["flow_loss"], steps_done)
                writer.add_scalar("train/flow_loss_raw", last_metrics["flow_loss_raw"], steps_done)
                writer.add_scalar("train/reward_loss", last_metrics["reward_loss"], steps_done)
                writer.add_scalar("train/continuation_loss", last_metrics["continuation_loss"], steps_done)
                writer.add_scalar("train/terminal_recall", last_metrics["terminal_recall"], steps_done)
                writer.add_scalar("train/false_term_rate", last_metrics["false_term_rate"], steps_done)
                writer.add_scalar("train/mean_cont_logit", last_metrics["mean_cont_logit"], steps_done)
                writer.add_scalar("train/mean_pred_reward", last_metrics["mean_pred_reward"], steps_done)
                writer.add_scalar("train/mean_target_reward", last_metrics["mean_target_reward"], steps_done)
                writer.add_scalar("train/reward_mae", last_metrics["reward_mae"], steps_done)
                writer.add_scalar("train/dudt_abs_max", last_metrics["dudt_abs_max"], steps_done)
                writer.add_scalar("train/v_state_rms", last_metrics["v_state_rms"], steps_done)
                writer.add_scalar("train/correction_rms", last_metrics["correction_rms"], steps_done)
                writer.add_scalar("train/time_diff_max", last_metrics["time_diff_max"], steps_done)
                writer.add_scalar("train/ctx_pnorm", last_metrics["ctx_pnorm"], steps_done)
                writer.add_scalar("train/dyn_pnorm", last_metrics["dyn_pnorm"], steps_done)
                for key, val in last_metrics.items():
                    if key.startswith("dyn_") and key.endswith("_norm"):
                        writer.add_scalar(f"train/{key}", val, steps_done)
            if config.checkpoint_every > 0 and steps_done % config.checkpoint_every == 0:
                ckpt_path = resume_ckpt_dir / f"step{steps_done}.pt"
                torch.save({
                    "context_encoder": context_encoder.state_dict(),
                    "dynamics_adapter": dynamics_adapter.state_dict(),
                    "dynamics_adapter_ema": dynamics_adapter_ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": steps_done,
                    "normalization": normalization.state_dict(),
                    "metrics": last_metrics,
                    "config": config,
                }, ckpt_path)
                print(f"Saved resume checkpoint: {ckpt_path}")
    finally:
        writer.close()

    save_stage0_artifacts(
        config=config,
        context_encoder=context_encoder,
        dynamics_adapter=dynamics_adapter_ema,
        normalization=normalization,
        metrics=last_metrics,
    )


def move_world_model_batch_to_device(batch: WorldModelBatch, device: torch.device) -> WorldModelBatch:
    values = {}
    for field in fields(batch):
        value = getattr(batch, field.name)
        values[field.name] = value.to(device) if isinstance(value, torch.Tensor) else value
    return WorldModelBatch(**values)


def save_stage0_artifacts(
    config: Stage0Config,
    context_encoder: ContextEncoder,
    dynamics_adapter: MeanFlowDynamicsAdapter,
    normalization: Normalization,
    metrics: dict[str, float],
) -> None:
    dataset_tag = config.dataset_id or config.env_id
    artifact_dir = config.artifact_root / "checkpoints" / "stage0" / dataset_tag
    artifact_dir.mkdir(parents=True, exist_ok=True)

    artifact_id = f"wm_meanflow_ctxH{config.context_length}_predK{config.prediction_horizon}_seed{config.seed}"
    checkpoint_path = artifact_dir / f"{artifact_id}.pt"
    manifest_path = artifact_dir / f"{artifact_id}.json"

    torch.save(
        {
            "context_encoder": context_encoder.state_dict(),
            "dynamics_adapter": dynamics_adapter.state_dict(),
            "normalization": normalization.state_dict(),
            "config": config,
            "metrics": metrics,
        },
        checkpoint_path,
    )

    manifest = CheckpointManifest(
        stage="stage0",
        artifact_type="world_model",
        artifact_id=artifact_id,
        seed=config.seed,
        created_at=utc_timestamp(),
        env_id=config.env_id,
        dataset_id=config.dataset_id,
        model_family="meanflow",
        context_length=config.context_length,
        prediction_horizon=config.prediction_horizon,
        hidden_dim=config.hidden_dim,
        metrics_summary=metrics,
        config_path=str(config.dataset_path) if config.dataset_path is not None else None,
    )
    manifest.to_json(manifest_path)
    print(f"Saved checkpoint to {checkpoint_path}")
    print(f"Saved manifest to {manifest_path}")
