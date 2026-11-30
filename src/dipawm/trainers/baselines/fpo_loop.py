from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from dipawm.config import BaselineFpoConfig
from dipawm.data import Normalization, load_offline_episodes
from dipawm.envs import GymEnv, make_gym_env
from dipawm.models.policy.baseline_flow import BaselineFlowPolicy
from dipawm.models.value.baseline import BaselineValueModel
from dipawm.rollout.baseline_fpo import collect_baseline_fpo_episode, merge_baseline_fpo_batches
from dipawm.utils import CheckpointManifest, create_adamw, maybe_compile, resolve_device, seed_everything, utc_timestamp

from .fpo import BaselineFpoTrainer


def run_baseline_fpo(config: BaselineFpoConfig, env: GymEnv | None = None) -> None:
    seed_everything(config.seed)
    device = resolve_device(config.device)

    if config.dataset_path is None:
        raise ValueError("BaselineFpoConfig requires dataset_path for normalization fitting.")
    episodes = load_offline_episodes(config.dataset_path)
    if not episodes:
        raise ValueError("Normalization dataset is empty.")
    obs_dim = episodes[0].states.shape[-1]
    act_dim = episodes[0].actions.shape[-1]
    normalization = Normalization()

    policy = BaselineFlowPolicy(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=config.hidden_dim,
        depth=config.depth,
        num_heads=config.num_heads,
        action_horizon=config.action_horizon,
    ).to(device)
    value_model = BaselineValueModel(obs_dim=obs_dim, hidden_dim=config.hidden_dim).to(device)
    policy = maybe_compile(policy)
    value_model = maybe_compile(value_model)

    trainer = BaselineFpoTrainer(
        policy=policy,
        value_model=value_model,
        policy_optimizer=create_adamw(policy.parameters(), lr=config.policy_learning_rate),
        value_optimizer=create_adamw(value_model.parameters(), lr=config.value_learning_rate),
        fpo_clipping_epsilon=config.fpo_clipping_epsilon,
        normalize_advantage=config.normalize_advantage,
    )

    owned_env = False
    if env is None:
        env = make_gym_env(config.env_id)
        owned_env = True

    log_dir = config.output_root / config.experiment_name / f"seed{config.seed}"
    writer = SummaryWriter(log_dir=str(log_dir))
    final_metrics: dict[str, float] = {}
    try:
        for step in range(config.train_steps):
            policy.eval()
            annotated_batches = []
            episode_returns = []
            for episode_idx in range(config.episodes_per_step):
                episode = collect_baseline_fpo_episode(
                    env=env,
                    policy=policy,
                    normalization=normalization,
                    action_horizon=config.action_horizon,
                    fpo_samples=config.fpo_samples,
                    num_policy_flow_steps=config.num_policy_flow_steps,
                    gamma=config.gamma,
                    device=device,
                    seed=config.seed + step * config.episodes_per_step + episode_idx,
                    deterministic=config.deterministic_collection,
                )
                episode_returns.append(episode.episode_return)
                annotated_batches.append(trainer.annotate_rollout(episode))

            policy.train()
            value_model.train()
            batch = merge_baseline_fpo_batches(annotated_batches)
            metrics = trainer.update_policy_and_value(batch)
            final_metrics = metrics

            if (step + 1) % 100 == 0 or step == 0:
                mean_return = sum(episode_returns) / len(episode_returns)
                print(
                    f"step={step + 1} "
                    f"mean_return={mean_return:.2f} "
                    f"policy_loss={metrics['policy_loss']:.6f} "
                    f"value_loss={metrics['value_loss']:.6f} "
                    f"ratio_mean={metrics['ratio_mean']:.4f}"
                )
                writer.add_scalar("train/mean_return", mean_return, step + 1)
                writer.add_scalar("train/policy_loss", metrics["policy_loss"], step + 1)
                writer.add_scalar("train/value_loss", metrics["value_loss"], step + 1)
                writer.add_scalar("train/ratio_mean", metrics["ratio_mean"], step + 1)
    finally:
        writer.close()
        _save_baseline_fpo_artifacts(config=config, trainer=trainer, normalization=normalization, metrics=final_metrics)
        if owned_env and env is not None:
            env.close()


def _save_baseline_fpo_artifacts(
    config: BaselineFpoConfig,
    trainer: BaselineFpoTrainer,
    normalization,
    metrics: dict[str, float],
) -> None:
    dataset_tag = config.dataset_id or config.env_id
    artifact_dir = config.artifact_root / "checkpoints" / "baselines" / "fpo" / dataset_tag
    artifact_dir.mkdir(parents=True, exist_ok=True)

    artifact_id = f"baseline_fpo_{config.env_id}_seed{config.seed}"
    checkpoint_path = artifact_dir / f"{artifact_id}.pt"
    manifest_path = artifact_dir / f"{artifact_id}.json"

    torch.save(
        {
            "policy": trainer.policy.state_dict(),
            "value_model": trainer.value_model.state_dict(),
            "normalization": normalization.state_dict(),
            "config": config,
            "metrics": metrics,
        },
        checkpoint_path,
    )

    manifest = CheckpointManifest(
        stage="baseline",
        artifact_type="policy",
        artifact_id=artifact_id,
        seed=config.seed,
        created_at=utc_timestamp(),
        env_id=config.env_id,
        dataset_id=config.dataset_id,
        model_family="fpo_direct",
        prediction_horizon=config.action_horizon,
        hidden_dim=config.hidden_dim,
        metrics_summary=metrics,
    )
    manifest.to_json(manifest_path)
    print(f"Saved baseline FPO checkpoint to {checkpoint_path}")
    print(f"Saved baseline FPO manifest to {manifest_path}")
