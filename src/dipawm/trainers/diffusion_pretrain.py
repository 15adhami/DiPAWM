from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from dipawm.config import DiffusionPretrainConfig
from dipawm.data import (
    EpisodeReplayBuffer,
    load_offline_episodes,
    replay_window_to_diffusion_pretrain_batch,
)
from dipawm.objectives import DiffusionPretrainLoss, FlowMatchingLossConfig
from dipawm.utils import (
    CheckpointManifest,
    build_diffusion_policy_from_config,
    create_adamw,
    load_stage0_checkpoint,
    load_stage1_checkpoint,
    load_torch_artifact,
    maybe_compile,
    resolve_device,
    seed_everything,
    utc_timestamp,
)


def run_diffusion_pretraining(config: DiffusionPretrainConfig) -> None:
    if (config.stage1_replay_path is None) == (config.dataset_path is None):
        raise ValueError(
            "Diffusion pretraining takes exactly one replay source: set either stage1_replay_path "
            "(continues Stage 1's replay buffer) or dataset_path (offline dataset)."
        )
    if config.init_world_model_checkpoint is not None and config.stage1_world_model_checkpoint is not None:
        raise ValueError(
            "Diffusion pretraining takes exactly one context-encoder source: "
            "set either init_world_model_checkpoint (Stage 0, ablates Stage 1) or "
            "stage1_world_model_checkpoint (normal pipeline), not both."
        )
    if config.init_world_model_checkpoint is None and config.stage1_world_model_checkpoint is None:
        raise ValueError(
            "Diffusion pretraining requires init_world_model_checkpoint (Stage 0) or "
            "stage1_world_model_checkpoint (Stage 1)."
        )

    seed_everything(config.seed)
    device = resolve_device(config.device)

    replay = EpisodeReplayBuffer(
        context_length=config.context_length,
        prediction_horizon=config.prediction_horizon,
    )
    if config.stage1_replay_path is not None:
        replay_state = load_torch_artifact(config.stage1_replay_path)
        replay.load_state_dict(replay_state)
        print(f"[diffusion_pretrain] Loaded Stage 1 replay buffer ({replay.num_transitions} transitions).")
        if replay.num_transitions == 0:
            raise ValueError("Stage 1 replay buffer is empty.")
        sample_ep = next(iter(replay._episodes))
        obs_dim = sample_ep.states.shape[-1]
        act_dim = sample_ep.actions.shape[-1]
    else:
        episodes = load_offline_episodes(config.dataset_path)
        if not episodes:
            raise ValueError("Diffusion pretraining dataset is empty.")
        obs_dim = episodes[0].states.shape[-1]
        act_dim = episodes[0].actions.shape[-1]
        for episode in episodes:
            replay.add_episode(
                states=episode.states,
                actions=episode.actions,
                rewards=episode.rewards,
                dones=episode.dones,
            )

    if config.init_world_model_checkpoint is not None:
        context_encoder, _, normalization, _ = load_stage0_checkpoint(
            checkpoint_path=config.init_world_model_checkpoint,
            obs_dim=obs_dim,
            act_dim=act_dim,
        )
    else:
        context_encoder, _, normalization, _ = load_stage1_checkpoint(
            checkpoint_path=config.stage1_world_model_checkpoint,
            obs_dim=obs_dim,
            act_dim=act_dim,
        )
    context_encoder.to(device)
    context_encoder.eval()
    for param in context_encoder.parameters():
        param.requires_grad = False
    context_encoder = maybe_compile(context_encoder)

    policy = build_diffusion_policy_from_config(config, obs_dim=obs_dim, act_dim=act_dim).to(device)
    policy = maybe_compile(policy)
    optimizer = create_adamw(policy.parameters(), lr=config.learning_rate, beta1=config.adam_beta1, beta2=config.adam_beta2, weight_decay=config.adam_weight_decay, eps=config.adam_eps)
    objective = DiffusionPretrainLoss(FlowMatchingLossConfig(path_type=config.flow_matching_type))

    start_step = 0
    if config.resume_from_checkpoint is not None:
        start_step = _resume_from_checkpoint(config, policy, optimizer)
        print(f"[diffusion_pretrain] Resumed from step {start_step}")

    log_dir = config.output_root / config.experiment_name / f"seed{config.seed}"
    writer = SummaryWriter(log_dir=str(log_dir))
    last_metrics: dict[str, float] = {}
    completed_steps = start_step
    try:
        for step in range(start_step, config.train_steps):
            window = replay.sample_window(batch_size=config.batch_size)
            batch = replay_window_to_diffusion_pretrain_batch(window, normalization=normalization)
            batch = move_diffusion_batch_to_device(batch, device)

            policy.train()
            losses = objective(context_encoder=context_encoder, policy=policy, batch=batch)
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=config.grad_clip_norm)
            optimizer.step()
            completed_steps = step + 1
            last_metrics = {name: value.detach().item() for name, value in losses.items()}

            if (step + 1) % 100 == 0 or step == 0:
                print(f"step={step + 1} diffusion_loss={last_metrics['loss']:.6f}")
                writer.add_scalar("train/diffusion_loss", last_metrics["loss"], step + 1)

            if config.checkpoint_every > 0 and completed_steps % config.checkpoint_every == 0:
                _save_mid_checkpoint(config, policy, optimizer, completed_steps)
    finally:
        writer.close()
        save_diffusion_pretrain_artifacts(
            config=config,
            policy=policy,
            optimizer=optimizer,
            completed_steps=completed_steps,
            metrics=last_metrics,
        )


# Loading optimizer state also restores these, overriding the requested values.
_OPTIMIZER_SETTINGS = ("learning_rate", "adam_beta1", "adam_beta2", "adam_weight_decay", "adam_eps")


def _resume_from_checkpoint(
    config: DiffusionPretrainConfig, policy: torch.nn.Module, optimizer: torch.optim.Optimizer
) -> int:
    """Restore the policy and optimizer; return the number of steps already completed."""
    resume_data = load_torch_artifact(config.resume_from_checkpoint)
    completed_steps = resume_data["step"]
    if completed_steps >= config.train_steps:
        raise ValueError(
            f"{config.resume_from_checkpoint} has already completed {completed_steps} training steps, so there is "
            f"nothing left to train with train_steps={config.train_steps}. Increase --train-steps."
        )
    optimizer_state = resume_data["optimizer"]
    changed = [
        f"{name} (saved {getattr(resume_data['config'], name)}, requested {getattr(config, name)})"
        for name in _OPTIMIZER_SETTINGS
        if getattr(resume_data["config"], name) != getattr(config, name)
    ]
    if changed:
        raise ValueError(
            f"Cannot resume {config.resume_from_checkpoint} with different optimizer settings: {', '.join(changed)}."
        )
    policy.load_state_dict(resume_data["diffusion_policy"])
    optimizer.load_state_dict(optimizer_state)
    return completed_steps


def _checkpoint_payload(
    config: DiffusionPretrainConfig,
    policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    completed_steps: int,
) -> dict:
    """Everything a resumed run restores; shared by mid-run and final checkpoints."""
    return {
        "diffusion_policy": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": completed_steps,
        "config": config,
    }


def _world_model_source_tag(config: DiffusionPretrainConfig) -> str:
    if config.init_world_model_checkpoint is not None:
        return f"from-stage0={Path(config.init_world_model_checkpoint).stem}"
    if config.stage1_world_model_checkpoint is not None:
        return f"from-stage1={Path(config.stage1_world_model_checkpoint).stem}"
    return "from-stage1=unknown"


def _save_mid_checkpoint(
    config: DiffusionPretrainConfig,
    policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    completed_steps: int,
) -> None:
    dataset_tag = config.dataset_id or config.env_id
    ckpt_dir = config.artifact_root / "checkpoints" / "diffusion_pretrain" / dataset_tag / "mid"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"policy_fm_{_world_model_source_tag(config)}_seed{config.seed}_step{completed_steps}.pt"
    torch.save(_checkpoint_payload(config, policy, optimizer, completed_steps), path)
    print(f"[checkpoint] saved step {completed_steps} -> {path}")


def move_diffusion_batch_to_device(batch, device: torch.device):
    values = {}
    for field in fields(batch):
        value = getattr(batch, field.name)
        values[field.name] = value.to(device) if isinstance(value, torch.Tensor) else value
    return type(batch)(**values)


def save_diffusion_pretrain_artifacts(
    config: DiffusionPretrainConfig,
    policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    completed_steps: int,
    metrics: dict[str, float],
) -> None:
    dataset_tag = config.dataset_id or config.env_id
    artifact_dir = config.artifact_root / "checkpoints" / "diffusion_pretrain" / dataset_tag
    artifact_dir.mkdir(parents=True, exist_ok=True)

    artifact_id = f"policy_fm_{_world_model_source_tag(config)}_seed{config.seed}"
    checkpoint_path = artifact_dir / f"{artifact_id}.pt"
    manifest_path = artifact_dir / f"{artifact_id}.json"

    torch.save(
        {**_checkpoint_payload(config, policy, optimizer, completed_steps), "metrics": metrics},
        checkpoint_path,
    )

    manifest = CheckpointManifest(
        stage="diffusion_pretrain",
        artifact_type="policy",
        artifact_id=artifact_id,
        seed=config.seed,
        created_at=utc_timestamp(),
        env_id=config.env_id,
        dataset_id=config.dataset_id,
        model_family="flow_matching_policy",
        context_length=config.context_length,
        prediction_horizon=config.prediction_horizon,
        hidden_dim=config.hidden_dim,
        upstream_checkpoint_ids=[Path(config.init_world_model_checkpoint or config.stage1_world_model_checkpoint).stem],
        metrics_summary=metrics,
        config_path=str(config.init_world_model_checkpoint or config.stage1_world_model_checkpoint or ""),
    )
    manifest.to_json(manifest_path)
    print(f"Saved diffusion pretrain checkpoint to {checkpoint_path}")
    print(f"Saved diffusion pretrain manifest to {manifest_path}")
