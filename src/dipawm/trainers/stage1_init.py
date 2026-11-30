from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dipawm.config import Stage0Config, Stage0GaussianWarmstartConfig, Stage1Config
from dipawm.data.normalization import Normalization
from dipawm.models.context import ContextEncoder
from dipawm.models.dynamics import MeanFlowDynamicsAdapter
from dipawm.models.policy import GaussianPolicy
from dipawm.models.value import ValueModel
from dipawm.utils import load_stage0_checkpoint, load_stage0_gaussian_policy_checkpoint
from dipawm.utils.artifacts import build_stage1_models_from_config


@dataclass(slots=True)
class Stage1Initialization:
    context_encoder: ContextEncoder
    dynamics_adapter: MeanFlowDynamicsAdapter
    gaussian_policy: GaussianPolicy
    value_model: ValueModel
    normalization: Normalization
    stage0_config: Stage0Config | None


def initialize_stage1_components(
    config: Stage1Config,
    obs_dim: int,
    act_dim: int,
    normalization: Normalization | None = None,
) -> Stage1Initialization:
    if config.init_world_model_checkpoint is not None:
        context_encoder, dynamics_adapter, normalization, stage0_config = load_stage0_checkpoint(
            checkpoint_path=config.init_world_model_checkpoint,
            obs_dim=obs_dim,
            act_dim=act_dim,
        )
        hidden_dim = stage0_config.hidden_dim
    else:
        if normalization is None:
            raise ValueError("normalization must be provided when init_world_model_checkpoint is None.")
        context_encoder, dynamics_adapter = build_stage1_models_from_config(config, obs_dim=obs_dim, act_dim=act_dim)
        stage0_config = None
        hidden_dim = config.hidden_dim

    gaussian_policy = GaussianPolicy(obs_dim=obs_dim, hidden_dim=hidden_dim, act_dim=act_dim, log_std_min=config.policy_log_std_min, log_std_max=config.policy_log_std_max)
    value_model = ValueModel(obs_dim=obs_dim, hidden_dim=hidden_dim, num_bins=config.value_num_bins, label_smoothing=config.value_label_smoothing)
    if config.init_gaussian_policy_checkpoint is not None:
        warmstart_policy, warmstart_value_model, warmstart_config = load_stage0_gaussian_policy_checkpoint(
            checkpoint_path=config.init_gaussian_policy_checkpoint,
            obs_dim=obs_dim,
            hidden_dim=hidden_dim,
            act_dim=act_dim,
        )
        _require_matching_warmstart_settings(config, warmstart_config)
        # Only the weights are taken: the models above keep this run's own settings.
        gaussian_policy.load_state_dict(warmstart_policy.state_dict())
        if warmstart_value_model is not None:
            value_model.load_state_dict(warmstart_value_model.state_dict())

    return Stage1Initialization(
        context_encoder=context_encoder,
        dynamics_adapter=dynamics_adapter,
        gaussian_policy=gaussian_policy,
        value_model=value_model,
        normalization=normalization,
        stage0_config=stage0_config,
    )


def _require_matching_warmstart_settings(config: Stage1Config, warmstart_config: Stage0GaussianWarmstartConfig) -> None:
    mismatches = [
        f"{name} (checkpoint: {getattr(warmstart_config, name)}, Stage 1: {getattr(config, name)})"
        for name in ("policy_log_std_min", "policy_log_std_max", "value_num_bins")
        if getattr(warmstart_config, name) != getattr(config, name)
    ]
    if mismatches:
        raise ValueError("Stage 0 warmstart checkpoint does not match the Stage 1 config: " + "; ".join(mismatches))
