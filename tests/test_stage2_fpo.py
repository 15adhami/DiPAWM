from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from dipawm.config import DiffusionPretrainConfig, Stage0Config, Stage1Config, Stage2Config
from dipawm.data import Normalization
from dipawm.envs import GymEnv
from dipawm.models.context import ContextEncoder
from dipawm.models.dynamics import MeanFlowDynamicsAdapter
from dipawm.models.policy import DiffusionPolicy
from dipawm.models.value import ValueModel
from dipawm.rollout import imagine_fpo_rollout
from dipawm.trainers import run_stage2_fpo


class TinyContinuousEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, obs_dim: int = 3, act_dim: int = 2) -> None:
        super().__init__()
        self._obs_dim = obs_dim
        self.observation_space = gym.spaces.Box(low=-10.0, high=10.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32)
        self._step = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step = 0
        return np.zeros(self._obs_dim, dtype=np.float32), {}

    def step(self, action):
        self._step += 1
        obs = np.full(self._obs_dim, self._step, dtype=np.float32)
        reward = float(action.sum())
        terminated = self._step >= 4
        truncated = False
        return obs, reward, terminated, truncated, {}


def _unit_stats(obs_dim: int, act_dim: int) -> Normalization:
    return Normalization()


def test_imagine_fpo_rollout_returns_macro_chunk_batch() -> None:
    obs_dim = 5
    act_dim = 2
    hidden_dim = 32
    horizon = 4
    batch_size = 3

    macro_steps = 2
    chunk_size = 3
    rollout, dense = imagine_fpo_rollout(
        context_encoder=ContextEncoder(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim),
        dynamics_adapter=MeanFlowDynamicsAdapter(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim, depth=2, num_heads=4),
        diffusion_policy=DiffusionPolicy(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim, depth=2, num_heads=4),
        normalization=_unit_stats(obs_dim, act_dim),
        history_states=torch.randn(batch_size, horizon, obs_dim),
        history_actions=torch.randn(batch_size, horizon, act_dim),
        history_action_mask=torch.tensor([[True, True, True, False]] * batch_size),
        macro_steps=macro_steps,
        chunk_size=chunk_size,
        fpo_samples=3,
        sampling_schedule=[1.0, 0.5, 0.0],
        num_policy_flow_steps=3,
    )

    assert rollout.current_state.shape == (batch_size * 2, obs_dim)
    assert rollout.next_states.shape == (batch_size * 2, obs_dim)
    assert rollout.action_chunk.shape == (batch_size * 2, 3, act_dim)
    assert rollout.rewards.shape == (batch_size * 2, 1)
    assert rollout.continuation.shape == (batch_size * 2, 1)
    assert rollout.action_info.loss_eps.shape == (batch_size * 2, 3, 3, act_dim)
    assert rollout.action_info.initial_flow_loss.shape == (batch_size * 2, 3)

    dense_rows = batch_size * macro_steps * chunk_size
    assert dense.current_state.shape == (dense_rows, obs_dim)
    assert dense.next_state.shape == (dense_rows, obs_dim)
    assert dense.reward.shape == (dense_rows, 1)
    assert dense.continuation.shape == (dense_rows, 1)
    assert dense.context.pooled is None or dense.context.pooled.shape[0] == dense_rows
    assert dense.context.tokens.shape[0] == dense_rows


def test_stage2_fpo_runs_from_stage1_and_pretrain_checkpoints(tmp_path: Path) -> None:
    dataset_path = tmp_path / "offline_dataset.pt"
    episodes = [
        {
            "states": torch.randn(12, 5),
            "actions": torch.randn(11, 2),
            "rewards": torch.randn(11),
            "dones": torch.zeros(11),
        },
        {
            "states": torch.randn(13, 5),
            "actions": torch.randn(12, 2),
            "rewards": torch.randn(12),
            "dones": torch.zeros(12),
        },
    ]
    torch.save({"episodes": episodes}, dataset_path)

    stage1_config = Stage1Config(
        experiment_name="stage1-test",
        env_id="test-env",
        seed=0,
        init_world_model_checkpoint=tmp_path / "dummy_stage0.pt",
        dataset_path=dataset_path,
        dataset_id="test-dataset",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        batch_size=2,
        train_steps=1,
        world_model_learning_rate=1e-3,
        actor_learning_rate=1e-3,
        value_learning_rate=1e-3,
        imagination_horizon=2,
        imagination_batch_size=2,
        imagination_sampling_schedule=[1.0, 0.0],
        device="cpu",
    )
    stage1_checkpoint = tmp_path / "stage1.pt"
    torch.save(
        {
            "context_encoder": ContextEncoder(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4, context_length=4).state_dict(),
            "dynamics_adapter": MeanFlowDynamicsAdapter(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4, prediction_horizon=3, num_reward_bins=stage1_config.reward_num_bins).state_dict(),
            "gaussian_policy": {},
            "value_model": ValueModel(obs_dim=5, hidden_dim=32, num_bins=stage1_config.value_num_bins, label_smoothing=stage1_config.value_label_smoothing).state_dict(),
            "normalization": {
                "obs_mean": torch.zeros(5),
                "obs_std": torch.ones(5),
                "delta_mean": torch.zeros(5),
                "delta_std": torch.ones(5),
                "act_mean": torch.zeros(2),
                "act_std": torch.ones(2),
            },
            "config": stage1_config,
            "metrics": {"loss": 1.0},
        },
        stage1_checkpoint,
    )

    diffusion_config = DiffusionPretrainConfig(
        experiment_name="diffusion-pretrain-test",
        env_id="test-env",
        seed=0,
        stage1_world_model_checkpoint=stage1_checkpoint,
        dataset_path=dataset_path,
        dataset_id="test-dataset",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        depth=2,
        num_heads=4,
        batch_size=2,
        train_steps=1,
        learning_rate=1e-3,
        device="cpu",
    )
    diffusion_checkpoint = tmp_path / "diffusion_pretrain.pt"
    torch.save(
        {
            "diffusion_policy": DiffusionPolicy(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4).state_dict(),
            "config": diffusion_config,
            "metrics": {"loss": 1.0},
        },
        diffusion_checkpoint,
    )

    config = Stage2Config(
        experiment_name="stage2-fpo-test",
        env_id="test-env",
        seed=0,
        stage1_world_model_checkpoint=stage1_checkpoint,
        diffusion_pretrain_checkpoint=diffusion_checkpoint,
        policy_optimizer_backend="fpo",
        dataset_path=dataset_path,
        dataset_id="test-dataset",
        artifact_root=tmp_path / "artifacts",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        policy_depth=2, policy_num_heads=4,
        batch_size=2,
        train_steps=1,
        world_model_learning_rate=1e-3,
        policy_learning_rate=1e-3,
        value_learning_rate=1e-3,
        imagination_chunks=1,
        imagination_batch_size=2,
        lambda_return=0.95,
        fpo_samples=3,
        chunk_size=3,
        device="cpu",
    )
    run_stage2_fpo(config, env=GymEnv(TinyContinuousEnv(obs_dim=5, act_dim=2)))

    checkpoint_dir = tmp_path / "artifacts" / "checkpoints" / "stage2" / "test-dataset"
    checkpoint_files = [p for p in checkpoint_dir.glob("*.pt") if not p.stem.endswith("_replay")]
    manifest_files = list(checkpoint_dir.glob("*.json"))
    assert len(checkpoint_files) == 1
    assert len(manifest_files) == 1


def test_stage2_fpo_checkpoint_and_resume(tmp_path: Path) -> None:
    dataset_path = tmp_path / "offline_dataset.pt"
    episodes = [
        {
            "states": torch.randn(12, 5),
            "actions": torch.randn(11, 2),
            "rewards": torch.randn(11),
            "dones": torch.zeros(11),
        },
        {
            "states": torch.randn(13, 5),
            "actions": torch.randn(12, 2),
            "rewards": torch.randn(12),
            "dones": torch.zeros(12),
        },
    ]
    torch.save({"episodes": episodes}, dataset_path)

    stage1_config = Stage1Config(
        experiment_name="stage1-test",
        env_id="test-env",
        seed=0,
        init_world_model_checkpoint=tmp_path / "dummy_stage0.pt",
        dataset_path=dataset_path,
        dataset_id="test-dataset",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        batch_size=2,
        train_steps=1,
        world_model_learning_rate=1e-3,
        actor_learning_rate=1e-3,
        value_learning_rate=1e-3,
        imagination_horizon=2,
        imagination_batch_size=2,
        imagination_sampling_schedule=[1.0, 0.0],
        device="cpu",
    )
    stage1_checkpoint = tmp_path / "stage1.pt"
    torch.save(
        {
            "context_encoder": ContextEncoder(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4, context_length=4).state_dict(),
            "dynamics_adapter": MeanFlowDynamicsAdapter(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4, prediction_horizon=3, num_reward_bins=stage1_config.reward_num_bins).state_dict(),
            "gaussian_policy": {},
            "value_model": ValueModel(obs_dim=5, hidden_dim=32, num_bins=stage1_config.value_num_bins, label_smoothing=stage1_config.value_label_smoothing).state_dict(),
            "normalization": {
                "obs_mean": torch.zeros(5),
                "obs_std": torch.ones(5),
                "delta_mean": torch.zeros(5),
                "delta_std": torch.ones(5),
                "act_mean": torch.zeros(2),
                "act_std": torch.ones(2),
            },
            "config": stage1_config,
            "metrics": {"loss": 1.0},
        },
        stage1_checkpoint,
    )

    diffusion_config = DiffusionPretrainConfig(
        experiment_name="diffusion-pretrain-test",
        env_id="test-env",
        seed=0,
        stage1_world_model_checkpoint=stage1_checkpoint,
        dataset_path=dataset_path,
        dataset_id="test-dataset",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        depth=2,
        num_heads=4,
        batch_size=2,
        train_steps=1,
        learning_rate=1e-3,
        device="cpu",
    )
    diffusion_checkpoint = tmp_path / "diffusion_pretrain.pt"
    torch.save(
        {
            "diffusion_policy": DiffusionPolicy(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4).state_dict(),
            "config": diffusion_config,
            "metrics": {"loss": 1.0},
        },
        diffusion_checkpoint,
    )

    base_kwargs = dict(
        experiment_name="stage2-fpo-resume-test",
        env_id="test-env",
        seed=0,
        stage1_world_model_checkpoint=stage1_checkpoint,
        diffusion_pretrain_checkpoint=diffusion_checkpoint,
        policy_optimizer_backend="fpo",
        dataset_path=dataset_path,
        dataset_id="test-dataset",
        artifact_root=tmp_path / "artifacts",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        policy_depth=2, policy_num_heads=4,
        batch_size=2,
        world_model_learning_rate=1e-3,
        policy_learning_rate=1e-3,
        value_learning_rate=1e-3,
        imagination_chunks=1,
        imagination_batch_size=2,
        lambda_return=0.95,
        fpo_samples=3,
        chunk_size=3,
        device="cpu",
    )

    # checkpoint_every is measured in real env steps (not outer iterations); each outer
    # iteration here advances env_steps by far more than 1, so checkpoint_every=1 checkpoints
    # every iteration — avoids hardcoding this test's exact per-iteration env-step count.
    first_config = Stage2Config(train_steps=4, checkpoint_every=1, **base_kwargs)
    run_stage2_fpo(first_config, env=GymEnv(TinyContinuousEnv(obs_dim=5, act_dim=2)))

    mid_dir = tmp_path / "artifacts" / "checkpoints" / "stage2" / "test-dataset" / "mid"
    mid_checkpoints = sorted(p for p in mid_dir.glob("*_step*.pt") if not p.stem.endswith("_replay"))
    assert len(mid_checkpoints) == 4  # one per outer iteration

    mid_checkpoint_step2 = next(p for p in mid_checkpoints if "_step2." in p.name)
    resumed_data = torch.load(mid_checkpoint_step2, map_location="cpu", weights_only=False)
    assert resumed_data["step"] == 2
    assert "value_target_model" in resumed_data

    second_config = Stage2Config(
        train_steps=4,
        checkpoint_every=0,
        resume_from_checkpoint=mid_checkpoint_step2,
        **base_kwargs,
    )
    run_stage2_fpo(second_config, env=GymEnv(TinyContinuousEnv(obs_dim=5, act_dim=2)))  # should resume at step 2 and run 2 more steps without error


def test_stage2_fpo_runs_with_online_collection(tmp_path: Path) -> None:
    dataset_path = tmp_path / "offline_dataset.pt"
    episodes = [
        {
            "states": torch.randn(12, 3),
            "actions": torch.randn(11, 2),
            "rewards": torch.randn(11),
            "dones": torch.zeros(11),
        }
    ]
    torch.save({"episodes": episodes}, dataset_path)

    stage1_config = Stage1Config(
        experiment_name="stage1-test",
        env_id="tiny-env",
        seed=0,
        init_world_model_checkpoint=tmp_path / "dummy_stage0.pt",
        dataset_path=dataset_path,
        dataset_id="tiny-dataset",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        device="cpu",
    )
    stage1_checkpoint = tmp_path / "stage1.pt"
    torch.save(
        {
            "context_encoder": ContextEncoder(obs_dim=3, act_dim=2, hidden_dim=32, depth=2, num_heads=4, context_length=4).state_dict(),
            "dynamics_adapter": MeanFlowDynamicsAdapter(obs_dim=3, act_dim=2, hidden_dim=32, depth=2, num_heads=4, prediction_horizon=3, num_reward_bins=stage1_config.reward_num_bins).state_dict(),
            "gaussian_policy": {},
            "value_model": ValueModel(obs_dim=3, hidden_dim=32, num_bins=stage1_config.value_num_bins, label_smoothing=stage1_config.value_label_smoothing).state_dict(),
            "normalization": {
                "obs_mean": torch.zeros(3),
                "obs_std": torch.ones(3),
                "delta_mean": torch.zeros(3),
                "delta_std": torch.ones(3),
                "act_mean": torch.zeros(2),
                "act_std": torch.ones(2),
            },
            "config": stage1_config,
            "metrics": {"loss": 1.0},
        },
        stage1_checkpoint,
    )

    diffusion_config = DiffusionPretrainConfig(
        experiment_name="diffusion-pretrain-test",
        env_id="tiny-env",
        seed=0,
        stage1_world_model_checkpoint=stage1_checkpoint,
        dataset_path=dataset_path,
        dataset_id="tiny-dataset",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        depth=2,
        num_heads=4,
        device="cpu",
    )
    diffusion_checkpoint = tmp_path / "diffusion_pretrain.pt"
    torch.save(
        {
            "diffusion_policy": DiffusionPolicy(obs_dim=3, act_dim=2, hidden_dim=32, depth=2, num_heads=4).state_dict(),
            "config": diffusion_config,
            "metrics": {"loss": 1.0},
        },
        diffusion_checkpoint,
    )

    config = Stage2Config(
        experiment_name="stage2-fpo-online-test",
        env_id="tiny-env",
        seed=0,
        stage1_world_model_checkpoint=stage1_checkpoint,
        diffusion_pretrain_checkpoint=diffusion_checkpoint,
        policy_optimizer_backend="fpo",
        dataset_path=dataset_path,
        dataset_id="tiny-dataset",
        artifact_root=tmp_path / "artifacts",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        policy_depth=2, policy_num_heads=4,
        batch_size=1,
        train_steps=1,
        world_model_learning_rate=1e-3,
        policy_learning_rate=1e-3,
        value_learning_rate=1e-3,
        imagination_chunks=1,
        imagination_batch_size=1,
        lambda_return=0.95,
        fpo_samples=2,
        chunk_size=3,
        real_chunks_per_train_step=1,
        deterministic_collection=True,
        device="cpu",
    )
    run_stage2_fpo(config, env=GymEnv(TinyContinuousEnv()))

    checkpoint_dir = tmp_path / "artifacts" / "checkpoints" / "stage2" / "tiny-dataset"
    assert len([p for p in checkpoint_dir.glob("*.pt") if not p.stem.endswith("_replay")]) == 1


def test_stage2_fpo_runs_from_stage0_ablation_path(tmp_path: Path) -> None:
    """Stage 1 ablation: Diffusion Pretrain and Stage 2 both source their world model
    directly from a Stage 0 checkpoint, skipping Stage 1 entirely."""
    dataset_path = tmp_path / "offline_dataset.pt"
    episodes = [
        {
            "states": torch.randn(12, 5),
            "actions": torch.randn(11, 2),
            "rewards": torch.randn(11),
            "dones": torch.zeros(11),
        },
        {
            "states": torch.randn(13, 5),
            "actions": torch.randn(12, 2),
            "rewards": torch.randn(12),
            "dones": torch.zeros(12),
        },
    ]
    torch.save({"episodes": episodes}, dataset_path)

    stage0_config = Stage0Config(
        experiment_name="stage0-test",
        env_id="test-env",
        seed=0,
        dataset_path=dataset_path,
        dataset_id="test-dataset",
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
    stage0_checkpoint = tmp_path / "stage0.pt"
    torch.save(
        {
            "context_encoder": ContextEncoder(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4, context_length=4).state_dict(),
            "dynamics_adapter": MeanFlowDynamicsAdapter(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4, prediction_horizon=3, num_reward_bins=stage0_config.reward_num_bins).state_dict(),
            "normalization": {
                "obs_mean": torch.zeros(5),
                "obs_std": torch.ones(5),
                "delta_mean": torch.zeros(5),
                "delta_std": torch.ones(5),
                "act_mean": torch.zeros(2),
                "act_std": torch.ones(2),
            },
            "config": stage0_config,
            "metrics": {"loss": 1.0},
        },
        stage0_checkpoint,
    )

    diffusion_config = DiffusionPretrainConfig(
        experiment_name="diffusion-pretrain-from-stage0-test",
        env_id="test-env",
        seed=0,
        init_world_model_checkpoint=stage0_checkpoint,
        dataset_path=dataset_path,
        dataset_id="test-dataset",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        depth=2,
        num_heads=4,
        batch_size=2,
        train_steps=1,
        learning_rate=1e-3,
        device="cpu",
    )
    diffusion_checkpoint = tmp_path / "diffusion_pretrain.pt"
    torch.save(
        {
            "diffusion_policy": DiffusionPolicy(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4).state_dict(),
            "config": diffusion_config,
            "metrics": {"loss": 1.0},
        },
        diffusion_checkpoint,
    )

    config = Stage2Config(
        experiment_name="stage2-fpo-from-stage0-test",
        env_id="test-env",
        seed=0,
        stage0_world_model_checkpoint=stage0_checkpoint,
        diffusion_pretrain_checkpoint=diffusion_checkpoint,
        policy_optimizer_backend="fpo",
        dataset_path=dataset_path,
        dataset_id="test-dataset",
        artifact_root=tmp_path / "artifacts",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        policy_depth=2, policy_num_heads=4,
        batch_size=2,
        train_steps=1,
        world_model_learning_rate=1e-3,
        policy_learning_rate=1e-3,
        value_learning_rate=1e-3,
        imagination_chunks=1,
        imagination_batch_size=2,
        lambda_return=0.95,
        fpo_samples=3,
        chunk_size=3,
        device="cpu",
    )
    run_stage2_fpo(config, env=GymEnv(TinyContinuousEnv(obs_dim=5, act_dim=2)))

    checkpoint_dir = tmp_path / "artifacts" / "checkpoints" / "stage2" / "test-dataset"
    checkpoint_files = [p for p in checkpoint_dir.glob("*.pt") if not p.stem.endswith("_replay")]
    manifest_files = list(checkpoint_dir.glob("*.json"))
    assert len(checkpoint_files) == 1
    assert len(manifest_files) == 1
    assert "from-stage0=" in checkpoint_files[0].name


def test_stage2_fpo_runs_from_random_init_policy(tmp_path: Path) -> None:
    """FPO ablation: omit diffusion_pretrain_checkpoint entirely so Stage 2 starts from a
    freshly random-initialized flow policy instead of a BC-pretrained one."""
    dataset_path = tmp_path / "offline_dataset.pt"
    episodes = [
        {
            "states": torch.randn(12, 5),
            "actions": torch.randn(11, 2),
            "rewards": torch.randn(11),
            "dones": torch.zeros(11),
        },
        {
            "states": torch.randn(13, 5),
            "actions": torch.randn(12, 2),
            "rewards": torch.randn(12),
            "dones": torch.zeros(12),
        },
    ]
    torch.save({"episodes": episodes}, dataset_path)

    stage1_config = Stage1Config(
        experiment_name="stage1-test",
        env_id="test-env",
        seed=0,
        init_world_model_checkpoint=tmp_path / "dummy_stage0.pt",
        dataset_path=dataset_path,
        dataset_id="test-dataset",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        batch_size=2,
        train_steps=1,
        world_model_learning_rate=1e-3,
        actor_learning_rate=1e-3,
        value_learning_rate=1e-3,
        imagination_horizon=2,
        imagination_batch_size=2,
        imagination_sampling_schedule=[1.0, 0.0],
        device="cpu",
    )
    stage1_checkpoint = tmp_path / "stage1.pt"
    torch.save(
        {
            "context_encoder": ContextEncoder(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4, context_length=4).state_dict(),
            "dynamics_adapter": MeanFlowDynamicsAdapter(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4, prediction_horizon=3, num_reward_bins=stage1_config.reward_num_bins).state_dict(),
            "gaussian_policy": {},
            "value_model": ValueModel(obs_dim=5, hidden_dim=32, num_bins=stage1_config.value_num_bins, label_smoothing=stage1_config.value_label_smoothing).state_dict(),
            "normalization": {
                "obs_mean": torch.zeros(5),
                "obs_std": torch.ones(5),
                "delta_mean": torch.zeros(5),
                "delta_std": torch.ones(5),
                "act_mean": torch.zeros(2),
                "act_std": torch.ones(2),
            },
            "config": stage1_config,
            "metrics": {"loss": 1.0},
        },
        stage1_checkpoint,
    )

    config = Stage2Config(
        experiment_name="stage2-fpo-random-init-test",
        env_id="test-env",
        seed=0,
        stage1_world_model_checkpoint=stage1_checkpoint,
        diffusion_pretrain_checkpoint=None,
        policy_optimizer_backend="fpo",
        dataset_path=dataset_path,
        dataset_id="test-dataset",
        artifact_root=tmp_path / "artifacts",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        policy_depth=2, policy_num_heads=4,
        batch_size=2,
        train_steps=1,
        world_model_learning_rate=1e-3,
        policy_learning_rate=1e-3,
        value_learning_rate=1e-3,
        imagination_chunks=1,
        imagination_batch_size=2,
        lambda_return=0.95,
        fpo_samples=3,
        chunk_size=3,
        device="cpu",
    )
    run_stage2_fpo(config, env=GymEnv(TinyContinuousEnv(obs_dim=5, act_dim=2)))

    checkpoint_dir = tmp_path / "artifacts" / "checkpoints" / "stage2" / "test-dataset"
    checkpoint_files = [p for p in checkpoint_dir.glob("*.pt") if not p.stem.endswith("_replay")]
    manifest_files = list(checkpoint_dir.glob("*.json"))
    assert len(checkpoint_files) == 1
    assert len(manifest_files) == 1
    assert "from-scratch" in checkpoint_files[0].name


def test_stage2_fpo_context_encoder_lr_scale_trains_encoder(tmp_path: Path) -> None:
    """context_encoder_lr_scale ablation: a scale > 0.0 trains the context encoder jointly
    with the dynamics adapter (mirrors Stage 1's context_encoder_lr_scale), instead of the
    default frozen behavior."""
    dataset_path = tmp_path / "offline_dataset.pt"
    episodes = [
        {
            "states": torch.randn(12, 5),
            "actions": torch.randn(11, 2),
            "rewards": torch.randn(11),
            "dones": torch.zeros(11),
        },
        {
            "states": torch.randn(13, 5),
            "actions": torch.randn(12, 2),
            "rewards": torch.randn(12),
            "dones": torch.zeros(12),
        },
    ]
    torch.save({"episodes": episodes}, dataset_path)

    stage1_config = Stage1Config(
        experiment_name="stage1-test",
        env_id="test-env",
        seed=0,
        init_world_model_checkpoint=tmp_path / "dummy_stage0.pt",
        dataset_path=dataset_path,
        dataset_id="test-dataset",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        batch_size=2,
        train_steps=1,
        world_model_learning_rate=1e-3,
        actor_learning_rate=1e-3,
        value_learning_rate=1e-3,
        imagination_horizon=2,
        imagination_batch_size=2,
        imagination_sampling_schedule=[1.0, 0.0],
        device="cpu",
    )
    initial_context_encoder = ContextEncoder(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4, context_length=4)
    stage1_checkpoint = tmp_path / "stage1.pt"
    torch.save(
        {
            "context_encoder": initial_context_encoder.state_dict(),
            "dynamics_adapter": MeanFlowDynamicsAdapter(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4, prediction_horizon=3, num_reward_bins=stage1_config.reward_num_bins).state_dict(),
            "gaussian_policy": {},
            "value_model": ValueModel(obs_dim=5, hidden_dim=32, num_bins=stage1_config.value_num_bins, label_smoothing=stage1_config.value_label_smoothing).state_dict(),
            "normalization": {
                "obs_mean": torch.zeros(5),
                "obs_std": torch.ones(5),
                "delta_mean": torch.zeros(5),
                "delta_std": torch.ones(5),
                "act_mean": torch.zeros(2),
                "act_std": torch.ones(2),
            },
            "config": stage1_config,
            "metrics": {"loss": 1.0},
        },
        stage1_checkpoint,
    )

    diffusion_config = DiffusionPretrainConfig(
        experiment_name="diffusion-pretrain-test",
        env_id="test-env",
        seed=0,
        stage1_world_model_checkpoint=stage1_checkpoint,
        dataset_path=dataset_path,
        dataset_id="test-dataset",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        depth=2,
        num_heads=4,
        batch_size=2,
        train_steps=1,
        learning_rate=1e-3,
        device="cpu",
    )
    diffusion_checkpoint = tmp_path / "diffusion_pretrain.pt"
    torch.save(
        {
            "diffusion_policy": DiffusionPolicy(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4).state_dict(),
            "config": diffusion_config,
            "metrics": {"loss": 1.0},
        },
        diffusion_checkpoint,
    )

    config = Stage2Config(
        experiment_name="stage2-fpo-context-lr-scale-test",
        env_id="test-env",
        seed=0,
        stage1_world_model_checkpoint=stage1_checkpoint,
        diffusion_pretrain_checkpoint=diffusion_checkpoint,
        policy_optimizer_backend="fpo",
        dataset_path=dataset_path,
        dataset_id="test-dataset",
        artifact_root=tmp_path / "artifacts",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        policy_depth=2, policy_num_heads=4,
        batch_size=2,
        # 3 steps, not 1: on a completely fresh adapter (as loaded from this test's
        # from-scratch checkpoint), state_head/reward_head/continuation_head AND the AdaLN
        # gates are all zero-initialized. Step 0: only the zero-init heads get gradient (a
        # linear layer's own weight gradient doesn't need its weight to be nonzero). Step 1:
        # the heads are now nonzero, so gradient finally reaches the AdaLN gates and they move
        # off zero. Step 2 is the first step where the gates are nonzero going into the forward
        # pass, letting the prepended context token (h_token) actually influence the output —
        # only then does the context encoder receive a nonzero gradient.
        train_steps=3,
        world_model_learning_rate=1e-3,
        context_encoder_lr_scale=0.5,
        policy_learning_rate=1e-3,
        value_learning_rate=1e-3,
        imagination_chunks=1,
        imagination_batch_size=2,
        lambda_return=0.95,
        fpo_samples=3,
        chunk_size=3,
        device="cpu",
    )
    run_stage2_fpo(config, env=GymEnv(TinyContinuousEnv(obs_dim=5, act_dim=2)))

    checkpoint_dir = tmp_path / "artifacts" / "checkpoints" / "stage2" / "test-dataset"
    checkpoint_files = [p for p in checkpoint_dir.glob("*.pt") if not p.stem.endswith("_replay")]
    assert len(checkpoint_files) == 1
    saved = torch.load(checkpoint_files[0], map_location="cpu", weights_only=False)
    trained_state = saved["context_encoder"]
    initial_state = initial_context_encoder.state_dict()
    assert any(
        not torch.equal(trained_state[name], initial_state[name]) for name in initial_state
    ), "context encoder parameters should change when context_encoder_lr_scale > 0.0"


def test_stage2_fpo_rejects_both_or_neither_world_model_sources(tmp_path: Path) -> None:
    from dipawm.trainers.stage2_init import initialize_stage2_components

    diffusion_checkpoint = tmp_path / "diffusion_pretrain.pt"
    stage0_checkpoint = tmp_path / "stage0.pt"
    stage1_checkpoint = tmp_path / "stage1.pt"

    neither_config = Stage2Config(
        experiment_name="neither-test",
        env_id="test-env",
        diffusion_pretrain_checkpoint=diffusion_checkpoint,
    )
    try:
        initialize_stage2_components(neither_config, obs_dim=5, act_dim=2)
        assert False, "expected ValueError when neither world-model checkpoint is set"
    except ValueError:
        pass

    both_config = Stage2Config(
        experiment_name="both-test",
        env_id="test-env",
        stage0_world_model_checkpoint=stage0_checkpoint,
        stage1_world_model_checkpoint=stage1_checkpoint,
        diffusion_pretrain_checkpoint=diffusion_checkpoint,
    )
    try:
        initialize_stage2_components(both_config, obs_dim=5, act_dim=2)
        assert False, "expected ValueError when both world-model checkpoints are set"
    except ValueError:
        pass


@pytest.mark.parametrize("sources", [(), ("stage1_replay_path", "dataset_path")], ids=["neither", "both"])
def test_stage2_fpo_takes_exactly_one_replay_source(tmp_path: Path, sources: tuple[str, ...]) -> None:
    config = Stage2Config(
        stage1_world_model_checkpoint=tmp_path / "stage1.pt",
        diffusion_pretrain_checkpoint=tmp_path / "diffusion_pretrain.pt",
        artifact_root=tmp_path / "artifacts",
        **{name: tmp_path / f"{name}.pt" for name in sources},
    )
    with pytest.raises(ValueError, match="exactly one replay source"):
        run_stage2_fpo(config)
