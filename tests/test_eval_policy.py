from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dipawm.config import EvalConfig, Stage2Config
from dipawm.data.normalization import Normalization
from dipawm.data.replay import Episode
from dipawm.eval import policy_eval, run_policy_eval
from dipawm.models.value import ValueModel
from dipawm.utils.artifacts import build_stage1_models_from_config, build_stage2_diffusion_policy_from_config

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_policy.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("eval_policy_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def _write_stage2_fpo_checkpoint(path: Path, obs_dim: int, act_dim: int) -> None:
    config = Stage2Config(
        hidden_dim=32,
        encoder_depth=1, encoder_num_heads=4,
        adapter_depth=1, adapter_num_heads=4,
        policy_depth=1, policy_num_heads=4,
        context_length=4,
        prediction_horizon=3,
        chunk_size=2,
    )
    context_encoder, dynamics_adapter = build_stage1_models_from_config(config, obs_dim=obs_dim, act_dim=act_dim)
    diffusion_policy = build_stage2_diffusion_policy_from_config(config, obs_dim=obs_dim, act_dim=act_dim)
    value_model = ValueModel(obs_dim=obs_dim, hidden_dim=32, num_bins=config.value_num_bins)
    torch.save(
        {
            "context_encoder": context_encoder.state_dict(),
            "dynamics_adapter": dynamics_adapter.state_dict(),
            "diffusion_policy": diffusion_policy.state_dict(),
            "value_model": value_model.state_dict(),
            "normalization": Normalization().state_dict(),
            "config": config,
        },
        path,
    )


def test_stage2_fpo_evaluation_executes_chunks_of_the_trained_size(tmp_path: Path, monkeypatch) -> None:
    checkpoint_path = tmp_path / "stage2_fpo.pt"
    _write_stage2_fpo_checkpoint(checkpoint_path, obs_dim=5, act_dim=2)
    script = _load_script()

    env = SimpleNamespace(spec=SimpleNamespace(obs_dim=5, act_dim=2), close=lambda: None)
    horizons: list[int] = []

    def fake_collect(**kwargs) -> Episode:
        horizons.append(kwargs["action_horizon"])
        return Episode(states=torch.zeros(2, 5), actions=torch.zeros(1, 2), rewards=torch.zeros(1), dones=torch.zeros(1))

    monkeypatch.setattr(policy_eval, "make_gym_env", lambda env_id: env)
    monkeypatch.setattr(policy_eval, "collect_diffusion_policy_episode", fake_collect)
    monkeypatch.setattr(sys, "argv", [
        "eval_policy.py", str(checkpoint_path),
        "--checkpoint_type", "stage2_fpo",
        "--env_id", "unused",
        "--num_episodes", "1",
        "--device", "cpu",
    ])

    script.main()

    assert horizons == [2]


def test_script_flags_become_config_fields_and_unset_flags_keep_config_defaults(monkeypatch) -> None:
    script = _load_script()
    received: list[EvalConfig] = []
    monkeypatch.setattr(script, "run_policy_eval", received.append)
    required = ["model.pt", "--checkpoint_type", "stage1", "--env_id", "tiny"]

    script.main(required)
    script.main(required + [
        "--num_episodes", "3", "--seed", "4", "--device", "cpu", "--deterministic", "--max_steps", "5",
        "--num_policy_flow_steps", "6", "--stage1_checkpoint", "stage1.pt", "--output", "result.json",
    ])

    required_fields = {"checkpoint": Path("model.pt"), "checkpoint_type": "stage1", "env_id": "tiny"}
    assert received == [
        EvalConfig(**required_fields),
        EvalConfig(
            **required_fields, num_episodes=3, seed=4, device="cpu", deterministic=True, max_steps=5,
            num_policy_flow_steps=6, stage1_checkpoint=Path("stage1.pt"), output=Path("result.json"),
        ),
    ]


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"checkpoint_type": "stage1", "env_id": "tiny"}, "checkpoint"),
        ({"checkpoint": Path("model.pt"), "env_id": "tiny"}, "checkpoint_type"),
        ({"checkpoint": Path("model.pt"), "checkpoint_type": "stage3", "env_id": "tiny"}, "checkpoint_type"),
        ({"checkpoint": Path("model.pt"), "checkpoint_type": "stage1"}, "env_id"),
    ],
)
def test_incomplete_eval_config_is_rejected_before_an_env_is_made(settings, message, monkeypatch) -> None:
    def make_no_env(env_id):
        raise AssertionError("created an env for an invalid config")

    monkeypatch.setattr(policy_eval, "make_gym_env", make_no_env)

    with pytest.raises(ValueError, match=message):
        run_policy_eval(EvalConfig(device="cpu", **settings))


def test_an_env_made_for_evaluation_is_closed_when_it_fails(tmp_path: Path, monkeypatch) -> None:
    closes: list[bool] = []
    env = SimpleNamespace(spec=SimpleNamespace(obs_dim=5, act_dim=2), close=lambda: closes.append(True))
    monkeypatch.setattr(policy_eval, "make_gym_env", lambda env_id: env)

    with pytest.raises(FileNotFoundError):
        run_policy_eval(EvalConfig(
            checkpoint=tmp_path / "missing.pt", checkpoint_type="stage1", env_id="tiny", device="cpu"
        ))

    assert closes == [True]
