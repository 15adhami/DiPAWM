from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from dipawm.config import (
    BaselineDsrlConfig,
    BaselineFpoConfig,
    DiffusionPretrainConfig,
    Stage0Config,
    Stage0GaussianWarmstartConfig,
    Stage1Config,
    Stage2Config,
    Stage2DsrlConfig,
)
from dipawm.data.normalization import Normalization
from dipawm.models.context import ContextEncoder
from dipawm.models.dynamics import MeanFlowDynamicsAdapter
from dipawm.models.dsrl import DsrlActor, DsrlCritic
from dipawm.models.policy import DiffusionPolicy, GaussianPolicy
from dipawm.models.policy.baseline_flow import BaselineFlowPolicy
from dipawm.models.value import BaselineValueModel, ValueModel


def load_torch_artifact(path: str | Path) -> dict[str, Any]:
    # Checkpoints saved on Windows pickle Path fields (e.g. Stage0Config.dataset_path)
    # as WindowsPath. Unpickling a WindowsPath on POSIX raises NotImplementedError
    # (pathlib enforces this), so alias it to PosixPath for the duration of the load.
    # The resulting string won't resolve as a real path on Linux, but nothing here
    # re-opens those fields from disk — they're carried along as config metadata.
    # On Windows the alias must NOT be applied: it would make every Path()/unpickled
    # WindowsPath instantiate a PosixPath, which pathlib forbids there.
    import os
    import pathlib
    if os.name == "nt":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    else:
        original_windows_path = pathlib.WindowsPath
        pathlib.WindowsPath = pathlib.PosixPath
        try:
            payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        finally:
            pathlib.WindowsPath = original_windows_path
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint artifact must be a dict.")
    return payload


def build_stage0_models_from_config(config: Stage0Config, obs_dim: int, act_dim: int) -> tuple[ContextEncoder, MeanFlowDynamicsAdapter]:
    context_encoder = ContextEncoder(
        obs_dim=obs_dim, act_dim=act_dim, hidden_dim=config.hidden_dim,
        depth=config.encoder_depth, num_heads=config.encoder_num_heads,
        context_length=config.context_length, mlp_ratio=config.encoder_mlp_ratio,
        pooling_mode=config.pooling_mode, dropout=config.context_dropout,
    )
    dynamics_adapter = MeanFlowDynamicsAdapter(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=config.hidden_dim,
        depth=config.adapter_depth,
        num_heads=config.adapter_num_heads,
        mlp_ratio=config.adapter_mlp_ratio,
        timestep_embed_dim=config.adapter_timestep_embed_dim,
        prediction_horizon=config.prediction_horizon,
        num_reward_bins=config.reward_num_bins,
    )
    return context_encoder, dynamics_adapter


def load_stage0_checkpoint(
    checkpoint_path: str | Path,
    obs_dim: int,
    act_dim: int,
) -> tuple[ContextEncoder, MeanFlowDynamicsAdapter, Normalization, Stage0Config | None]:
    artifact = load_torch_artifact(checkpoint_path)
    config = artifact.get("config")
    if config is None or not isinstance(config, Stage0Config):
        raise ValueError("Stage 0 checkpoint must contain a Stage0Config object.")

    context_encoder, dynamics_adapter = build_stage0_models_from_config(config, obs_dim=obs_dim, act_dim=act_dim)
    context_encoder.load_state_dict(artifact["context_encoder"])
    dynamics_adapter.load_state_dict(artifact["dynamics_adapter"])
    normalization = Normalization.from_state_dict(artifact["normalization"])
    return context_encoder, dynamics_adapter, normalization, config


def load_stage0_gaussian_policy_checkpoint(
    checkpoint_path: str | Path,
    obs_dim: int,
    hidden_dim: int,
    act_dim: int,
) -> tuple[GaussianPolicy, ValueModel | None, Stage0GaussianWarmstartConfig]:
    """Load a Stage 0b warmstart checkpoint, building both models from its saved config.

    hidden_dim is that of the world model the models will be used with.  The value
    model is None only if the checkpoint was made with value_train_steps=0.
    """
    artifact = load_torch_artifact(checkpoint_path)
    config = artifact.get("config")
    if config is None or not isinstance(config, Stage0GaussianWarmstartConfig):
        raise ValueError("Stage 0 warmstart checkpoint must contain a Stage0GaussianWarmstartConfig object.")
    if config.hidden_dim != hidden_dim:
        raise ValueError(
            f"Stage 0 warmstart checkpoint has hidden_dim={config.hidden_dim}, "
            f"but the world model has hidden_dim={hidden_dim}."
        )

    policy = GaussianPolicy(
        obs_dim=obs_dim, hidden_dim=config.hidden_dim, act_dim=act_dim,
        log_std_min=config.policy_log_std_min, log_std_max=config.policy_log_std_max,
    )
    policy.load_state_dict(artifact["gaussian_policy"])

    value_model: ValueModel | None = None
    if "value_model" in artifact:
        value_model = ValueModel(obs_dim=obs_dim, hidden_dim=config.hidden_dim, num_bins=config.value_num_bins)
        value_model.load_state_dict(artifact["value_model"])
        print("[load_stage0_gaussian_policy] loaded pre-trained ValueModel from checkpoint")
    elif config.value_train_steps > 0:
        raise ValueError(
            f"Stage 0 warmstart checkpoint has no value model although value_train_steps={config.value_train_steps}. "
            "Mid-training saves do not include one; use the checkpoint written at the end of the run."
        )
    else:
        print("[load_stage0_gaussian_policy] no ValueModel in checkpoint (value_train_steps=0)")
    return policy, value_model, config


def build_stage1_models_from_config(config: Stage1Config, obs_dim: int, act_dim: int) -> tuple[ContextEncoder, MeanFlowDynamicsAdapter]:
    context_encoder = ContextEncoder(
        obs_dim=obs_dim, act_dim=act_dim, hidden_dim=config.hidden_dim,
        depth=config.encoder_depth, num_heads=config.encoder_num_heads,
        context_length=config.context_length, mlp_ratio=config.encoder_mlp_ratio,
        pooling_mode=config.pooling_mode, dropout=config.context_dropout,
    )
    dynamics_adapter = MeanFlowDynamicsAdapter(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=config.hidden_dim,
        depth=config.adapter_depth,
        num_heads=config.adapter_num_heads,
        mlp_ratio=config.adapter_mlp_ratio,
        timestep_embed_dim=config.adapter_timestep_embed_dim,
        prediction_horizon=config.prediction_horizon,
        num_reward_bins=config.reward_num_bins,
    )
    return context_encoder, dynamics_adapter


def load_stage1_checkpoint(
    checkpoint_path: str | Path,
    obs_dim: int,
    act_dim: int,
) -> tuple[ContextEncoder, MeanFlowDynamicsAdapter, Normalization, Stage1Config]:
    artifact = load_torch_artifact(checkpoint_path)
    config = artifact.get("config")
    if config is None or not isinstance(config, Stage1Config):
        raise ValueError("Stage 1 checkpoint must contain a Stage1Config object.")

    context_encoder, dynamics_adapter = build_stage1_models_from_config(config, obs_dim=obs_dim, act_dim=act_dim)
    context_encoder.load_state_dict(artifact["context_encoder"])
    dynamics_adapter.load_state_dict(artifact["dynamics_adapter"])
    normalization = Normalization.from_state_dict(artifact["normalization"])
    return context_encoder, dynamics_adapter, normalization, config


def load_gaussian_policy_from_stage1_checkpoint(
    checkpoint_path: str | Path,
    obs_dim: int,
    act_dim: int,
) -> GaussianPolicy:
    artifact = load_torch_artifact(checkpoint_path)
    config = artifact.get("config")
    if config is None or not isinstance(config, Stage1Config):
        raise ValueError("Stage 1 checkpoint must contain a Stage1Config object.")
    policy = GaussianPolicy(
        obs_dim=obs_dim, hidden_dim=config.hidden_dim, act_dim=act_dim,
        log_std_min=config.policy_log_std_min, log_std_max=config.policy_log_std_max,
    )
    policy.load_state_dict(artifact["gaussian_policy"])
    return policy


def build_diffusion_policy_from_config(config: DiffusionPretrainConfig, obs_dim: int, act_dim: int) -> DiffusionPolicy:
    return DiffusionPolicy(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=config.hidden_dim,
        depth=config.depth,
        num_heads=config.num_heads,
        mlp_ratio=config.policy_mlp_ratio,
    )


def build_stage2_diffusion_policy_from_config(config: Stage2Config, obs_dim: int, act_dim: int) -> DiffusionPolicy:
    return DiffusionPolicy(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=config.hidden_dim,
        depth=config.policy_depth,
        num_heads=config.policy_num_heads,
        mlp_ratio=config.policy_mlp_ratio,
    )


def load_diffusion_pretrain_checkpoint(
    checkpoint_path: str | Path,
    obs_dim: int,
    act_dim: int,
) -> tuple[DiffusionPolicy, DiffusionPretrainConfig]:
    artifact = load_torch_artifact(checkpoint_path)
    config = artifact.get("config")
    if config is None or not isinstance(config, DiffusionPretrainConfig):
        raise ValueError("Diffusion pretrain checkpoint must contain a DiffusionPretrainConfig object.")

    policy = build_diffusion_policy_from_config(config, obs_dim=obs_dim, act_dim=act_dim)
    policy.load_state_dict(artifact["diffusion_policy"])
    return policy, config


def load_stage2_fpo_checkpoint(
    checkpoint_path: str | Path,
    obs_dim: int,
    act_dim: int,
) -> tuple[ContextEncoder, MeanFlowDynamicsAdapter, DiffusionPolicy, ValueModel, Normalization, Stage2Config]:
    artifact = load_torch_artifact(checkpoint_path)
    config = artifact.get("config")
    if config is None or not isinstance(config, Stage2Config):
        raise ValueError("Stage 2 checkpoint must contain a Stage2Config object.")
    if config.policy_optimizer_backend != "fpo":
        raise ValueError("load_stage2_fpo_checkpoint only supports FPO checkpoints.")

    context_encoder, dynamics_adapter = build_stage1_models_from_config(config, obs_dim=obs_dim, act_dim=act_dim)
    diffusion_policy = build_stage2_diffusion_policy_from_config(config, obs_dim=obs_dim, act_dim=act_dim)
    value_model = ValueModel(obs_dim=obs_dim, hidden_dim=config.hidden_dim, num_bins=config.value_num_bins, label_smoothing=config.value_label_smoothing)

    context_encoder.load_state_dict(artifact["context_encoder"])
    dynamics_adapter.load_state_dict(artifact["dynamics_adapter"])
    diffusion_policy.load_state_dict(artifact["diffusion_policy"])
    value_model.load_state_dict(artifact["value_model"])
    normalization = Normalization.from_state_dict(artifact["normalization"])
    return context_encoder, dynamics_adapter, diffusion_policy, value_model, normalization, config


def load_baseline_fpo_checkpoint(
    checkpoint_path: str | Path,
    obs_dim: int,
    act_dim: int,
) -> tuple[BaselineFlowPolicy, BaselineValueModel, Normalization, BaselineFpoConfig]:
    artifact = load_torch_artifact(checkpoint_path)
    config = artifact.get("config")
    if config is None or not isinstance(config, BaselineFpoConfig):
        raise ValueError("Baseline FPO checkpoint must contain a BaselineFpoConfig object.")

    policy = BaselineFlowPolicy(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=config.hidden_dim,
        depth=config.depth,
        num_heads=config.num_heads,
        action_horizon=config.action_horizon,
    )
    value_model = BaselineValueModel(obs_dim=obs_dim, hidden_dim=config.hidden_dim)
    policy.load_state_dict(artifact["policy"])
    value_model.load_state_dict(artifact["value_model"])
    normalization = Normalization.from_state_dict(artifact["normalization"])
    return policy, value_model, normalization, config


def load_baseline_dsrl_checkpoint(
    checkpoint_path: str | Path,
    obs_dim: int,
    act_dim: int,
) -> tuple[DsrlActor, BaselineFlowPolicy, Normalization, BaselineDsrlConfig]:
    artifact = load_torch_artifact(checkpoint_path)
    config = artifact.get("config")
    if config is None or not isinstance(config, BaselineDsrlConfig):
        raise ValueError("Baseline DSRL checkpoint must contain a BaselineDsrlConfig object.")

    noise_dim = config.action_horizon * act_dim
    actor = DsrlActor(
        feature_dim=obs_dim,
        action_horizon=config.action_horizon,
        act_dim=act_dim,
        hidden_dim=config.actor_hidden_dim,
        num_layers=config.actor_num_layers,
        action_magnitude=config.action_magnitude,
    )
    policy = BaselineFlowPolicy(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=config.policy_hidden_dim,
        depth=config.policy_depth,
        num_heads=config.policy_num_heads,
        action_horizon=config.action_horizon,
    )
    actor.load_state_dict(artifact["actor"])
    policy.load_state_dict(artifact["policy"])
    normalization = Normalization.from_state_dict(artifact["normalization"])
    return actor, policy, normalization, config


def load_stage2_dsrl_checkpoint(
    checkpoint_path: str | Path,
    obs_dim: int,
    act_dim: int,
) -> tuple[ContextEncoder, DiffusionPolicy, DsrlActor, DsrlCritic, Normalization, Stage2DsrlConfig]:
    artifact = load_torch_artifact(checkpoint_path)
    config = artifact.get("config")
    if config is None or not isinstance(config, Stage2DsrlConfig):
        raise ValueError("Stage 2 DSRL checkpoint must contain a Stage2DsrlConfig object.")

    context_encoder, dynamics_adapter, normalization, stage1_config = load_stage1_checkpoint(
        checkpoint_path=config.stage1_world_model_checkpoint,
        obs_dim=obs_dim,
        act_dim=act_dim,
    )
    diffusion_policy, _ = load_diffusion_pretrain_checkpoint(
        checkpoint_path=config.diffusion_pretrain_checkpoint,
        obs_dim=obs_dim,
        act_dim=act_dim,
    )

    noise_dim = config.action_horizon * act_dim
    feature_dim = obs_dim + stage1_config.hidden_dim
    actor = DsrlActor(
        feature_dim=feature_dim,
        action_horizon=config.action_horizon,
        act_dim=act_dim,
        hidden_dim=config.actor_hidden_dim,
        num_layers=config.actor_num_layers,
        action_magnitude=config.action_magnitude,
    )
    critic = DsrlCritic(
        feature_dim=feature_dim,
        noise_dim=noise_dim,
        hidden_dim=config.critic_hidden_dim,
        num_layers=config.critic_num_layers,
    )
    actor.load_state_dict(artifact["actor"])
    critic.load_state_dict(artifact["critic"])
    return context_encoder, diffusion_policy, actor, critic, normalization, config
