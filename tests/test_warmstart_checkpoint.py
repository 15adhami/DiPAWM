"""Stage 0b warmstart checkpoints: models are rebuilt with the settings they were trained with."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dipawm.config import Stage0Config, Stage0GaussianWarmstartConfig, Stage1Config
from dipawm.data.normalization import Normalization
from dipawm.trainers import initialize_stage1_components, run_stage0_warmstart
from dipawm.utils import load_stage0_gaussian_policy_checkpoint
from dipawm.utils.artifacts import build_stage0_models_from_config

OBS_DIM = 3
ACT_DIM = 2
# Deliberately unlike the defaults of both the configs and the model classes.
SETTINGS = {"policy_log_std_min": -1.5, "policy_log_std_max": 0.5, "value_num_bins": 41}


def _train_warmstart(root: Path, **overrides) -> tuple[Path, Path]:
    """Run the real warmstart trainer; return the world-model and warmstart checkpoints."""
    dataset = root / "dataset.pt"
    torch.save(
        {"episodes": [{"states": torch.randn(7, OBS_DIM), "actions": torch.rand(6, ACT_DIM),
                       "rewards": torch.ones(6), "dones": torch.zeros(6)}]},
        dataset,
    )
    stage0 = Stage0Config(
        context_length=4, prediction_horizon=2, hidden_dim=32, encoder_depth=1, encoder_num_heads=4,
        adapter_depth=1, adapter_num_heads=4, device="cpu",
    )
    encoder, dynamics = build_stage0_models_from_config(stage0, obs_dim=OBS_DIM, act_dim=ACT_DIM)
    world_model = root / "world_model.pt"
    torch.save(
        {"config": stage0, "context_encoder": encoder.state_dict(), "dynamics_adapter": dynamics.state_dict(),
         "normalization": Normalization().state_dict()},
        world_model,
    )
    config = Stage0GaussianWarmstartConfig(
        dataset_path=dataset, dataset_id="tiny", init_world_model_checkpoint=world_model,
        artifact_root=root / "artifacts", output_root=root / "runs", batch_size=4, train_steps=2,
        value_train_steps=2, eval_episodes=0, device="cpu",
    )
    run_stage0_warmstart(dataclasses.replace(config, **{**SETTINGS, **overrides}))
    return world_model, root / "artifacts" / "checkpoints" / "stage0" / "tiny" / "gaussian_bc_seed0.pt"


def _stage1_config(world_model: Path, warmstart: Path, **overrides) -> Stage1Config:
    settings = {**SETTINGS, "value_label_smoothing": 0.1, **overrides}
    return Stage1Config(init_world_model_checkpoint=world_model, init_gaussian_policy_checkpoint=warmstart, **settings)


def _assert_same_weights(model: torch.nn.Module, expected: dict) -> None:
    state = model.state_dict()
    assert state.keys() == expected.keys()
    assert all(torch.equal(state[name], expected[name]) for name in expected)


def test_loader_rebuilds_the_models_with_the_saved_settings(tmp_path: Path) -> None:
    _, warmstart = _train_warmstart(tmp_path)

    policy, value_model, config = load_stage0_gaussian_policy_checkpoint(
        warmstart, obs_dim=OBS_DIM, hidden_dim=32, act_dim=ACT_DIM
    )

    assert (policy.log_std_min, policy.log_std_max) == (-1.5, 0.5)
    assert value_model.net[-1].out_features == 41
    # context_length and hidden_dim come from the world model, not the requested config.
    assert (config.context_length, config.hidden_dim) == (4, 32)


def test_stage1_takes_the_weights_and_keeps_its_own_settings(tmp_path: Path) -> None:
    world_model, warmstart = _train_warmstart(tmp_path)
    saved = torch.load(warmstart, weights_only=False)

    init = initialize_stage1_components(_stage1_config(world_model, warmstart), obs_dim=OBS_DIM, act_dim=ACT_DIM)

    _assert_same_weights(init.gaussian_policy, saved["gaussian_policy"])
    _assert_same_weights(init.value_model, saved["value_model"])
    assert (init.gaussian_policy.log_std_min, init.gaussian_policy.log_std_max) == (-1.5, 0.5)
    assert init.value_model._two_hot.label_smoothing == 0.1


@pytest.mark.parametrize(
    "name, value", [("policy_log_std_min", -2.0), ("policy_log_std_max", 0.75), ("value_num_bins", 255)]
)
def test_stage1_rejects_different_settings(tmp_path: Path, name: str, value: float) -> None:
    world_model, warmstart = _train_warmstart(tmp_path)

    with pytest.raises(ValueError, match=name):
        initialize_stage1_components(
            _stage1_config(world_model, warmstart, **{name: value}), obs_dim=OBS_DIM, act_dim=ACT_DIM
        )


def test_skipped_value_pretraining_leaves_stage1_a_fresh_value_model(tmp_path: Path) -> None:
    world_model, warmstart = _train_warmstart(tmp_path, value_train_steps=0)

    init = initialize_stage1_components(_stage1_config(world_model, warmstart), obs_dim=OBS_DIM, act_dim=ACT_DIM)

    # A fresh value model has a zero output layer.
    assert torch.count_nonzero(init.value_model.net[-1].weight) == 0
    _assert_same_weights(init.gaussian_policy, torch.load(warmstart, weights_only=False)["gaussian_policy"])


def _rewrite(checkpoint: Path, change) -> None:
    payload = torch.load(checkpoint, weights_only=False)
    change(payload)
    torch.save(payload, checkpoint)


@pytest.mark.parametrize(
    "change, error, message",
    [
        (lambda payload: payload.pop("value_model"), ValueError, "has no value model"),
        (lambda payload: payload.pop("config"), ValueError, "Stage0GaussianWarmstartConfig"),
        (lambda payload: payload["value_model"].pop("state_proj.weight"), RuntimeError, "state_proj.weight"),
    ],
)
def test_incomplete_checkpoints_are_rejected(tmp_path: Path, change, error, message: str) -> None:
    world_model, warmstart = _train_warmstart(tmp_path)
    _rewrite(warmstart, change)

    with pytest.raises(error, match=message):
        initialize_stage1_components(_stage1_config(world_model, warmstart), obs_dim=OBS_DIM, act_dim=ACT_DIM)


def test_mid_run_save_cannot_initialise_stage1(tmp_path: Path, monkeypatch) -> None:
    from dipawm.trainers import stage0_warmstart

    save = stage0_warmstart._save_warmstart_checkpoint

    class _Stop(Exception):
        pass

    def save_then_stop(*args, **kwargs):
        save(*args, **kwargs)
        raise _Stop

    monkeypatch.setattr(stage0_warmstart, "_save_warmstart_checkpoint", save_then_stop)
    with pytest.raises(_Stop):
        _train_warmstart(tmp_path, save_every=1)

    with pytest.raises(ValueError, match="Mid-training saves"):
        load_stage0_gaussian_policy_checkpoint(
            tmp_path / "artifacts" / "checkpoints" / "stage0" / "tiny" / "gaussian_bc_seed0.pt",
            obs_dim=OBS_DIM, hidden_dim=32, act_dim=ACT_DIM,
        )


def _manifest_metrics(warmstart: Path) -> dict:
    return json.loads(warmstart.with_suffix(".json").read_text(encoding="utf-8"))["metrics_summary"]


def test_failed_evaluation_keeps_the_trained_models(tmp_path: Path, monkeypatch) -> None:
    from dipawm.trainers import stage0_warmstart

    def fail(**kwargs):
        raise ConnectionError("simulator went away")

    monkeypatch.setattr(stage0_warmstart, "make_gym_env", lambda env_id: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(stage0_warmstart, "collect_gaussian_policy_episode", fail)
    with pytest.raises(ConnectionError):
        _train_warmstart(tmp_path, env_id="unused", eval_episodes=1)

    warmstart = tmp_path / "artifacts" / "checkpoints" / "stage0" / "tiny" / "gaussian_bc_seed0.pt"
    _, value_model, _ = load_stage0_gaussian_policy_checkpoint(
        warmstart, obs_dim=OBS_DIM, hidden_dim=32, act_dim=ACT_DIM
    )
    assert value_model is not None
    assert "mean_eval_return" not in _manifest_metrics(warmstart)


def test_evaluation_score_is_recorded(tmp_path: Path, monkeypatch) -> None:
    from dipawm.trainers import stage0_warmstart

    episode = SimpleNamespace(rewards=torch.tensor([1.0, 2.0]), actions=torch.zeros(2, ACT_DIM))
    monkeypatch.setattr(stage0_warmstart, "make_gym_env", lambda env_id: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(stage0_warmstart, "collect_gaussian_policy_episode", lambda **kwargs: episode)

    _, warmstart = _train_warmstart(tmp_path, env_id="unused", eval_episodes=1)

    assert _manifest_metrics(warmstart)["mean_eval_return"] == 3.0


def test_hidden_dim_must_match_the_world_model(tmp_path: Path) -> None:
    _, warmstart = _train_warmstart(tmp_path)

    with pytest.raises(ValueError, match="hidden_dim"):
        load_stage0_gaussian_policy_checkpoint(warmstart, obs_dim=OBS_DIM, hidden_dim=64, act_dim=ACT_DIM)
