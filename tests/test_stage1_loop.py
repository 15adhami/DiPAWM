from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from dipawm.config import Stage0Config, Stage1Config
from dipawm.envs import GymEnv
from dipawm.models.context import ContextEncoder
from dipawm.models.dynamics import MeanFlowDynamicsAdapter
from dipawm.trainers import run_stage1


class _TinyEnv5D(gym.Env):
    """Minimal continuous env matching obs_dim=5, act_dim=2 for test_stage1_loop."""
    metadata = {"render_modes": []}

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(low=-10.0, high=10.0, shape=(5,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self._step = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step = 0
        return np.zeros(5, dtype=np.float32), {}

    def step(self, action):
        self._step += 1
        obs = np.full(5, float(self._step), dtype=np.float32)
        terminated = self._step >= 4
        return obs, float(action.sum()), terminated, False, {}


def test_stage1_loop_runs_from_stage0_checkpoint(tmp_path: Path) -> None:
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
        dataset_id="test-dataset",
        dataset_path=dataset_path,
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
    checkpoint_path = tmp_path / "stage0.pt"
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
        checkpoint_path,
    )

    config = Stage1Config(
        experiment_name="stage1-test",
        env_id="test-env",
        seed=0,
        init_world_model_checkpoint=checkpoint_path,
        dataset_path=dataset_path,
        dataset_id="test-dataset",
        artifact_root=tmp_path / "artifacts",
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
        warmup_transitions=10,   # collects ≥1 episode (mock env terminates after 4 steps)
        warmup_wm_steps=0,       # skip WM pre-training on warmup data to keep test fast
        device="cpu",
    )
    run_stage1(config, env=GymEnv(_TinyEnv5D()))

    checkpoint_dir = tmp_path / "artifacts" / "checkpoints" / "stage1" / "test-dataset"
    checkpoint_files = [p for p in checkpoint_dir.glob("*.pt") if not p.stem.endswith("_replay")]
    manifest_files = list(checkpoint_dir.glob("*.json"))
    assert len(checkpoint_files) == 1
    assert len(manifest_files) == 1


def test_stage1_loop_takes_dims_from_env_without_dataset(tmp_path: Path) -> None:
    config = Stage1Config(
        experiment_name="stage1-no-dataset-test",
        env_id="test-env",
        seed=0,
        init_world_model_checkpoint=None,
        artifact_root=tmp_path / "artifacts",
        output_root=tmp_path / "runs",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        batch_size=2,
        train_steps=1,
        imagination_horizon=2,
        imagination_batch_size=2,
        imagination_sampling_schedule=[1.0, 0.0],
        warmup_transitions=10,
        warmup_wm_steps=0,
        device="cpu",
    )
    assert config.dataset_path is None
    run_stage1(config, env=GymEnv(_TinyEnv5D()))

    checkpoint_dir = tmp_path / "artifacts" / "checkpoints" / "stage1" / "test-env"
    checkpoint_files = [p for p in checkpoint_dir.glob("*.pt") if not p.stem.endswith("_replay")]
    assert len(checkpoint_files) == 1
    artifact = torch.load(checkpoint_files[0], map_location="cpu", weights_only=False)
    assert artifact["context_encoder"]["state_proj.weight"].shape[-1] == 5
