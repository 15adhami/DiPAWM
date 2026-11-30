from __future__ import annotations

from pathlib import Path

import torch

from dipawm.config import DiffusionPretrainConfig, Stage0Config, Stage0GaussianWarmstartConfig, Stage1Config, Stage2Config
from dipawm.data.normalization import Normalization
from dipawm.models.context import ContextEncoder
from dipawm.models.dynamics import MeanFlowDynamicsAdapter
from dipawm.models.policy import DiffusionPolicy, GaussianPolicy
from dipawm.models.value import ValueModel
from dipawm.trainers import initialize_stage1_components
from dipawm.utils import load_stage0_checkpoint, load_stage2_fpo_checkpoint
from dipawm.utils.artifacts import load_gaussian_policy_from_stage1_checkpoint


def test_stage0_checkpoint_loading_and_stage1_initialization(tmp_path: Path) -> None:
    config = Stage0Config(
        experiment_name="stage0-test",
        env_id="test-env",
        dataset_id="test-dataset",
        dataset_path=tmp_path / "offline.pt",
        seed=0,
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        batch_size=2,
        train_steps=1,
        learning_rate=1e-3,
        device="cpu",
    )

    context_encoder = ContextEncoder(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4, context_length=4)
    dynamics_adapter = MeanFlowDynamicsAdapter(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4, prediction_horizon=3, num_reward_bins=config.reward_num_bins)
    gaussian_policy = GaussianPolicy(obs_dim=5, hidden_dim=32, act_dim=2)

    checkpoint_path = tmp_path / "stage0.pt"
    gaussian_path = tmp_path / "stage0_gaussian.pt"
    torch.save(
        {
            "context_encoder": context_encoder.state_dict(),
            "dynamics_adapter": dynamics_adapter.state_dict(),
            "normalization": Normalization().state_dict(),
            "config": config,
            "metrics": {"loss": 1.0},
        },
        checkpoint_path,
    )
    torch.save(
        {
            "config": Stage0GaussianWarmstartConfig(hidden_dim=32, value_train_steps=0),
            "gaussian_policy": gaussian_policy.state_dict(),
        },
        gaussian_path,
    )

    loaded_context, loaded_dynamics, normalization, loaded_config = load_stage0_checkpoint(
        checkpoint_path=checkpoint_path,
        obs_dim=5,
        act_dim=2,
    )
    assert isinstance(loaded_context, ContextEncoder)
    assert isinstance(loaded_dynamics, MeanFlowDynamicsAdapter)
    assert isinstance(normalization, Normalization)
    assert loaded_config.hidden_dim == 32

    stage1_config = Stage1Config(
        experiment_name="stage1-test",
        env_id="test-env",
        seed=0,
        init_world_model_checkpoint=checkpoint_path,
        init_gaussian_policy_checkpoint=gaussian_path,
        hidden_dim=32,
    )
    init = initialize_stage1_components(stage1_config, obs_dim=5, act_dim=2)
    assert isinstance(init.context_encoder, ContextEncoder)
    assert isinstance(init.dynamics_adapter, MeanFlowDynamicsAdapter)
    assert isinstance(init.gaussian_policy, GaussianPolicy)
    assert isinstance(init.value_model, ValueModel)
    assert isinstance(init.normalization, Normalization)


def test_stage2_fpo_checkpoint_loading(tmp_path: Path) -> None:
    stage1_checkpoint = tmp_path / "stage1.pt"
    diffusion_checkpoint = tmp_path / "diffusion_pretrain.pt"

    stage1_config = Stage1Config(
        experiment_name="stage1-test",
        env_id="test-env",
        seed=0,
        init_world_model_checkpoint=tmp_path / "dummy_stage0.pt",
        dataset_path=tmp_path / "offline.pt",
        dataset_id="test-dataset",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        device="cpu",
    )
    diffusion_config = DiffusionPretrainConfig(
        experiment_name="diffusion-pretrain-test",
        env_id="test-env",
        seed=0,
        stage1_world_model_checkpoint=stage1_checkpoint,
        dataset_path=tmp_path / "offline.pt",
        dataset_id="test-dataset",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        depth=2,
        num_heads=4,
        device="cpu",
    )
    stage2_config = Stage2Config(
        experiment_name="stage2-fpo-test",
        env_id="test-env",
        seed=0,
        stage1_world_model_checkpoint=stage1_checkpoint,
        diffusion_pretrain_checkpoint=diffusion_checkpoint,
        policy_optimizer_backend="fpo",
        dataset_path=tmp_path / "offline.pt",
        dataset_id="test-dataset",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        policy_depth=2, policy_num_heads=4,
        device="cpu",
    )

    checkpoint_path = tmp_path / "stage2_fpo.pt"
    torch.save(
        {
            "context_encoder": ContextEncoder(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4, context_length=4).state_dict(),
            "dynamics_adapter": MeanFlowDynamicsAdapter(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4, prediction_horizon=3, num_reward_bins=stage2_config.reward_num_bins).state_dict(),
            "diffusion_policy": DiffusionPolicy(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4).state_dict(),
            "value_model": ValueModel(obs_dim=5, hidden_dim=32, num_bins=stage2_config.value_num_bins, label_smoothing=stage2_config.value_label_smoothing).state_dict(),
            "normalization": Normalization().state_dict(),
            "config": stage2_config,
            "metrics": {"loss": 1.0},
        },
        checkpoint_path,
    )

    context_encoder, dynamics_adapter, diffusion_policy, value_model, normalization, loaded_config = load_stage2_fpo_checkpoint(
        checkpoint_path=checkpoint_path,
        obs_dim=5,
        act_dim=2,
    )
    assert isinstance(context_encoder, ContextEncoder)
    assert isinstance(dynamics_adapter, MeanFlowDynamicsAdapter)
    assert isinstance(diffusion_policy, DiffusionPolicy)
    assert isinstance(value_model, ValueModel)
    assert isinstance(normalization, Normalization)
    assert loaded_config.policy_optimizer_backend == "fpo"


def test_stage1_policy_is_rebuilt_with_its_saved_log_std_bounds(tmp_path: Path) -> None:
    config = Stage1Config(hidden_dim=32, policy_log_std_min=-1.5, policy_log_std_max=0.5)
    saved = GaussianPolicy(obs_dim=5, hidden_dim=32, act_dim=2).state_dict()
    checkpoint_path = tmp_path / "stage1.pt"
    torch.save({"config": config, "gaussian_policy": saved}, checkpoint_path)

    policy = load_gaussian_policy_from_stage1_checkpoint(checkpoint_path, obs_dim=5, act_dim=2)

    assert (policy.log_std_min, policy.log_std_max) == (-1.5, 0.5)
    assert all(torch.equal(policy.state_dict()[name], tensor) for name, tensor in saved.items())
