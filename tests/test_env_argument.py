"""Trainers and evaluation use an env passed by the caller and leave it open; they close only envs they made."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dipawm.config import EvalConfig, GaussianDirectPGConfig, GaussianSACConfig, Stage0GaussianWarmstartConfig
from dipawm.envs import GymEnv
from dipawm.eval import policy_eval
from dipawm.trainers import gaussian_direct_pg, gaussian_direct_sac, stage0_warmstart
from test_eval_policy import _write_stage2_fpo_checkpoint
from test_gaussian_direct_pg import _TruncatingEnv, _write_checkpoints


class _CountingEnv(_TruncatingEnv):
    def __init__(self) -> None:
        super().__init__()
        self.steps = 0
        self.closes = 0

    def step(self, action):
        self.steps += 1
        return super().step(action)

    def close(self) -> None:
        self.closes += 1


# Each runner starts one entry point on the env above (obs_dim 3, act_dim 2, 5-step episodes).
# It returns the module that would create the env, a call taking the env argument, and the env steps expected.


def _warmstart(root: Path, env_id: str):
    world_model, _ = _write_checkpoints(root)
    dataset = root / "dataset.pt"
    torch.save(
        {"episodes": [{"states": torch.randn(7, 3), "actions": torch.rand(6, 2),
                       "rewards": torch.ones(6), "dones": torch.zeros(6)}]},
        dataset,
    )
    config = Stage0GaussianWarmstartConfig(
        dataset_path=dataset, dataset_id="tiny", env_id=env_id, init_world_model_checkpoint=world_model,
        batch_size=4, train_steps=1, value_train_steps=0, eval_episodes=2, device="cpu",
        artifact_root=root / "artifacts", output_root=root / "runs",
    )
    return stage0_warmstart, lambda **env: stage0_warmstart.run_stage0_warmstart(config, **env), 10


def _direct_pg(root: Path, env_id: str):
    world_model, policy_checkpoint = _write_checkpoints(root)
    config = GaussianDirectPGConfig(
        init_world_model_checkpoint=world_model, init_gaussian_policy_checkpoint=policy_checkpoint,
        env_id=env_id, train_steps=1, n_steps=6, minibatch_size=6, ppo_epochs=1, device="cpu",
        artifact_root=root / "artifacts", output_root=root / "runs",
    )
    return gaussian_direct_pg, lambda **env: gaussian_direct_pg.run_gaussian_direct_pg(config, **env), 6


def _direct_sac(root: Path, env_id: str):
    config = GaussianSACConfig(
        env_id=env_id, train_steps=4, warmup_steps=2, batch_size=2, hidden_dim=32, device="cpu",
        artifact_root=root / "artifacts", output_root=root / "runs",
    )
    return gaussian_direct_sac, lambda **env: gaussian_direct_sac.run_gaussian_direct_sac(config, **env), 4


def _evaluation(root: Path, env_id: str):
    checkpoint = root / "stage2_fpo.pt"
    _write_stage2_fpo_checkpoint(checkpoint, obs_dim=3, act_dim=2)
    config = EvalConfig(
        checkpoint=checkpoint, checkpoint_type="stage2_fpo", env_id=env_id, num_episodes=2, device="cpu"
    )
    return policy_eval, lambda **env: policy_eval.run_policy_eval(config, **env), 10


ENTRY_POINTS = [_warmstart, _direct_pg, _direct_sac, _evaluation]


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_a_passed_env_is_used_and_left_open(entry_point, tmp_path: Path, monkeypatch) -> None:
    # No env_id: a passed env must be enough on its own.
    module, run, expected_steps = entry_point(tmp_path, env_id="")

    def make_no_env(env_id):
        raise AssertionError(f"created env {env_id!r} although one was passed")

    monkeypatch.setattr(module, "make_gym_env", make_no_env)
    env = _CountingEnv()

    run(env=GymEnv(env))

    assert (env.steps, env.closes) == (expected_steps, 0)


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_an_env_the_entry_point_creates_is_closed(entry_point, tmp_path: Path, monkeypatch) -> None:
    module, run, expected_steps = entry_point(tmp_path, env_id="tiny")
    env = _CountingEnv()
    monkeypatch.setattr(module, "make_gym_env", lambda env_id: GymEnv(env))

    run()

    assert (env.steps, env.closes) == (expected_steps, 1)
