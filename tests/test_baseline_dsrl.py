"""DSRL baseline: a short real training run, then reload what it saved."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from dipawm.config import BaselineDsrlConfig
from dipawm.envs import GymEnv
from dipawm.trainers.baselines import dsrl_loop
from dipawm.utils.artifacts import load_baseline_dsrl_checkpoint


class _ShortEnv(gym.Env):
    metadata = {"render_modes": []}
    episode_length = 8

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(-100.0, 100.0, shape=(3,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self._step = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step = 0
        return np.zeros(3, dtype=np.float32), {}

    def step(self, action):
        self._step += 1
        obs = np.full(3, 0.1 * self._step, dtype=np.float32)
        return obs, float(action.sum()), False, self._step >= self.episode_length, {}


def test_saved_checkpoints_reload_with_the_policy_used_in_training(tmp_path: Path, monkeypatch) -> None:
    dataset = tmp_path / "dataset.pt"
    episode = dict(states=torch.zeros(5, 3), actions=torch.zeros(4, 2), rewards=torch.zeros(4), dones=torch.zeros(4))
    torch.save({"episodes": [episode]}, dataset)

    built: list = []

    class _RecordedPolicy(dsrl_loop.BaselineFlowPolicy):
        def __init__(self, **kwargs) -> None:
            super().__init__(**kwargs)
            built.append(self)

    monkeypatch.setattr(dsrl_loop, "BaselineFlowPolicy", _RecordedPolicy)

    # save_every=1 covers the save during training as well as the one at the end.
    dsrl_loop.run_baseline_dsrl(
        BaselineDsrlConfig(
            dataset_path=dataset, dataset_id="tiny", env_id="tiny", device="cpu",
            artifact_root=tmp_path / "artifacts", output_root=tmp_path / "runs",
            policy_hidden_dim=32, policy_depth=1, policy_num_heads=4,
            actor_hidden_dim=32, critic_hidden_dim=32,
            warmup_steps=4, batch_size=4, train_steps=2, save_every=1,
        ),
        env=GymEnv(_ShortEnv()),
    )

    (policy,) = built
    saved = sorted((tmp_path / "artifacts").rglob("*.pt"))
    assert [path.stem.rsplit("_", 1)[1] for path in saved] == ["step000000", "step000001"]
    for path in saved:
        _, loaded, _, _ = load_baseline_dsrl_checkpoint(path, obs_dim=3, act_dim=2)
        expected = policy.state_dict()
        assert loaded.state_dict().keys() == expected.keys()
        assert all(torch.equal(tensor, expected[name]) for name, tensor in loaded.state_dict().items())
