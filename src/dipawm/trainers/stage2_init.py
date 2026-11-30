from __future__ import annotations

from dataclasses import dataclass

from dipawm.config import DiffusionPretrainConfig, Stage0Config, Stage1Config, Stage2Config
from dipawm.data.normalization import Normalization
from dipawm.models.context import ContextEncoder
from dipawm.models.dynamics import MeanFlowDynamicsAdapter
from dipawm.models.policy import DiffusionPolicy
from dipawm.models.value import ValueModel
import torch

from dipawm.utils import load_diffusion_pretrain_checkpoint, load_stage0_checkpoint, load_stage1_checkpoint
from dipawm.utils.artifacts import build_stage2_diffusion_policy_from_config, load_torch_artifact


@dataclass(slots=True)
class Stage2Initialization:
    context_encoder: ContextEncoder
    dynamics_adapter: MeanFlowDynamicsAdapter
    diffusion_policy: DiffusionPolicy
    value_model: ValueModel
    normalization: Normalization
    world_model_config: Stage0Config | Stage1Config
    diffusion_pretrain_config: DiffusionPretrainConfig | None


def initialize_stage2_components(
    config: Stage2Config,
    obs_dim: int,
    act_dim: int,
) -> Stage2Initialization:
    if config.stage0_world_model_checkpoint is not None and config.stage1_world_model_checkpoint is not None:
        raise ValueError(
            "Stage 2 initialization takes exactly one world-model source: set either "
            "stage0_world_model_checkpoint (Stage 0, ablates Stage 1) or "
            "stage1_world_model_checkpoint (normal pipeline), not both."
        )
    if config.stage0_world_model_checkpoint is None and config.stage1_world_model_checkpoint is None:
        raise ValueError(
            "Stage 2 initialization requires stage0_world_model_checkpoint or stage1_world_model_checkpoint."
        )

    world_model_checkpoint = config.stage0_world_model_checkpoint or config.stage1_world_model_checkpoint
    if config.stage0_world_model_checkpoint is not None:
        context_encoder, dynamics_adapter, normalization, world_model_config = load_stage0_checkpoint(
            checkpoint_path=world_model_checkpoint,
            obs_dim=obs_dim,
            act_dim=act_dim,
        )
    else:
        context_encoder, dynamics_adapter, normalization, world_model_config = load_stage1_checkpoint(
            checkpoint_path=world_model_checkpoint,
            obs_dim=obs_dim,
            act_dim=act_dim,
        )

    diffusion_pretrain_config: DiffusionPretrainConfig | None
    if config.diffusion_pretrain_checkpoint is not None:
        diffusion_policy, diffusion_pretrain_config = load_diffusion_pretrain_checkpoint(
            checkpoint_path=config.diffusion_pretrain_checkpoint,
            obs_dim=obs_dim,
            act_dim=act_dim,
        )
    else:
        # No BC pretrain: FPO-style random-initialized flow policy, ablating the
        # Diffusion Pretrain stage entirely (see DiffusionPretrainConfig docs).
        diffusion_policy = build_stage2_diffusion_policy_from_config(config, obs_dim=obs_dim, act_dim=act_dim)
        diffusion_pretrain_config = None

    value_model = ValueModel(obs_dim=obs_dim, hidden_dim=world_model_config.hidden_dim, num_bins=world_model_config.value_num_bins, label_smoothing=world_model_config.value_label_smoothing)
    world_model_artifact = load_torch_artifact(world_model_checkpoint)
    if "value_model" in world_model_artifact:
        value_model.load_state_dict(world_model_artifact["value_model"])

    return Stage2Initialization(
        context_encoder=context_encoder,
        dynamics_adapter=dynamics_adapter,
        diffusion_policy=diffusion_policy,
        value_model=value_model,
        normalization=normalization,
        world_model_config=world_model_config,
        diffusion_pretrain_config=diffusion_pretrain_config,
    )
