"""Direct PPO on the Gaussian policy: one full update from real checkpoint files."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from dipawm.config import GaussianDirectPGConfig, Stage0Config, Stage0GaussianWarmstartConfig
from dipawm.data.normalization import Normalization
from dipawm.envs import GymEnv
from dipawm.models.policy import GaussianPolicy
from dipawm.models.value import ValueModel
from dipawm.trainers import gaussian_direct_pg
from dipawm.utils.artifacts import build_stage0_models_from_config


class _TruncatingEnv(gym.Env):
    """Episodes end by time limit, so the value model also supplies the end-of-episode value."""

    metadata = {"render_modes": []}
    episode_length = 5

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


def _write_checkpoints(root: Path, value_train_steps: int = 1) -> tuple[Path, Path]:
    config = Stage0Config(
        context_length=4, prediction_horizon=3, hidden_dim=32, encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
    )
    context_encoder, dynamics_adapter = build_stage0_models_from_config(config, obs_dim=3, act_dim=2)
    world_model = root / "world_model.pt"
    torch.save(
        {
            "config": config,
            "context_encoder": context_encoder.state_dict(),
            "dynamics_adapter": dynamics_adapter.state_dict(),
            "normalization": Normalization().state_dict(),
        },
        world_model,
    )
    policy = root / "gaussian_policy.pt"
    payload = {
        "config": Stage0GaussianWarmstartConfig(hidden_dim=32, value_train_steps=value_train_steps),
        "gaussian_policy": GaussianPolicy(obs_dim=3, hidden_dim=32, act_dim=2).state_dict(),
    }
    if value_train_steps > 0:
        payload["value_model"] = ValueModel(obs_dim=3, hidden_dim=32).state_dict()
    torch.save(payload, policy)
    return world_model, policy


def test_one_update_trains_the_policy_and_the_value_model(tmp_path: Path, monkeypatch) -> None:
    world_model, policy_checkpoint = _write_checkpoints(tmp_path)
    monkeypatch.setattr(gaussian_direct_pg, "make_gym_env", lambda env_id: GymEnv(_TruncatingEnv()))

    loaded: dict = {}
    load = gaussian_direct_pg.load_stage0_gaussian_policy_checkpoint

    def load_and_keep(**kwargs):
        policy, value_model, warmstart_config = load(**kwargs)
        loaded["models"] = (policy, value_model)
        loaded["initial"] = [
            {name: tensor.clone() for name, tensor in model.state_dict().items()} for model in (policy, value_model)
        ]
        return policy, value_model, warmstart_config

    monkeypatch.setattr(gaussian_direct_pg, "load_stage0_gaussian_policy_checkpoint", load_and_keep)

    # 12 steps with 5-step episodes: two time-limit endings, then an episode still running at the end.
    gaussian_direct_pg.run_gaussian_direct_pg(
        GaussianDirectPGConfig(
            init_world_model_checkpoint=world_model, init_gaussian_policy_checkpoint=policy_checkpoint,
            env_id="tiny", train_steps=1, n_steps=12, minibatch_size=8, ppo_epochs=2, device="cpu",
            artifact_root=tmp_path / "artifacts", output_root=tmp_path / "runs",
        )
    )

    for model, initial in zip(loaded["models"], loaded["initial"]):
        final = model.state_dict()
        assert all(torch.isfinite(tensor).all() for tensor in final.values())
        assert any(not torch.equal(final[name], initial[name]) for name in initial)


class _NarrowActionEnv(_TruncatingEnv):
    """Rejects actions outside its limits; the limits are narrow so most policy samples need clipping."""

    low = np.array([-0.1, -0.2], dtype=np.float32)
    high = np.array([0.3, 0.2], dtype=np.float32)

    def __init__(self) -> None:
        super().__init__()
        self.action_space = gym.spaces.Box(self.low, self.high, dtype=np.float32)
        self.episodes: list[list[np.ndarray]] = []

    def reset(self, *, seed=None, options=None):
        self.episodes.append([])
        return super().reset(seed=seed, options=options)

    def step(self, action):
        if np.any(action < self.low) or np.any(action > self.high):
            raise ValueError(f"action {action} is outside the env limits")
        self.episodes[-1].append(np.array(action))
        return super().step(action)


def test_env_and_history_get_limited_actions_while_ppo_scores_the_raw_samples(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    world_model, policy_checkpoint = _write_checkpoints(tmp_path)
    env = _NarrowActionEnv()
    monkeypatch.setattr(gaussian_direct_pg, "make_gym_env", lambda env_id: GymEnv(env))

    histories: list[list[np.ndarray]] = []
    build = gaussian_direct_pg.build_history_window

    def build_and_keep(states, actions, context_length, act_dim):
        histories.append([np.array(action) for action in actions])
        return build(states, actions, context_length, act_dim)

    monkeypatch.setattr(gaussian_direct_pg, "build_history_window", build_and_keep)

    # With a zero actor learning rate the policy is unchanged during the update, so every PPO ratio is
    # exactly 1 only if the update scores the same actions that were scored during collection.
    gaussian_direct_pg.run_gaussian_direct_pg(
        GaussianDirectPGConfig(
            init_world_model_checkpoint=world_model, init_gaussian_policy_checkpoint=policy_checkpoint,
            env_id="tiny", train_steps=1, n_steps=12, minibatch_size=12, actor_learning_rate=0.0,
            device="cpu", artifact_root=tmp_path / "artifacts", output_root=tmp_path / "runs",
        )
    )

    sent = [action for episode in env.episodes for action in episode]
    assert len(sent) == 12
    assert any(np.any((action == env.low) | (action == env.high)) for action in sent)  # clipping happened
    # Every history window holds exactly the actions the env received in the current episode.
    for history in histories:
        if history:
            assert any(
                len(history) <= len(episode) and np.array_equal(np.stack(history), np.stack(episode[: len(history)]))
                for episode in env.episodes
            )
    assert "ratio=1.000" in capsys.readouterr().out


def test_a_checkpoint_without_a_value_model_is_rejected(tmp_path: Path, monkeypatch) -> None:
    world_model, policy_checkpoint = _write_checkpoints(tmp_path, value_train_steps=0)
    monkeypatch.setattr(gaussian_direct_pg, "make_gym_env", lambda env_id: GymEnv(_TruncatingEnv()))

    with pytest.raises(ValueError, match="needs a pretrained value model"):
        gaussian_direct_pg.run_gaussian_direct_pg(
            GaussianDirectPGConfig(
                init_world_model_checkpoint=world_model, init_gaussian_policy_checkpoint=policy_checkpoint,
                env_id="tiny", train_steps=1, device="cpu",
                artifact_root=tmp_path / "artifacts", output_root=tmp_path / "runs",
            )
        )
