from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from dipawm.config import DiffusionPretrainConfig, Stage0Config, Stage1Config
from dipawm.models.context import ContextEncoder
from dipawm.models.dynamics import MeanFlowDynamicsAdapter
from dipawm.trainers import diffusion_pretrain, run_diffusion_pretraining
from dipawm.utils import load_torch_artifact


def test_diffusion_pretraining_runs_from_stage1_checkpoint(tmp_path: Path) -> None:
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
            "value_model": {},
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

    config = DiffusionPretrainConfig(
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
        train_steps=2,
        learning_rate=1e-3,
        device="cpu",
        artifact_root=tmp_path / "artifacts",
    )
    run_diffusion_pretraining(config)

    checkpoint_dir = tmp_path / "artifacts" / "checkpoints" / "diffusion_pretrain" / "test-dataset"
    checkpoint_files = list(checkpoint_dir.glob("*.pt"))
    manifest_files = list(checkpoint_dir.glob("*.json"))
    assert len(checkpoint_files) == 1
    assert len(manifest_files) == 1


def _resumable_config(tmp_path: Path) -> DiffusionPretrainConfig:
    """A tiny four-step run with a mid-run checkpoint every two steps."""
    dataset_path = tmp_path / "offline_dataset.pt"
    episodes = [
        {
            "states": torch.randn(length + 1, 5),
            "actions": torch.randn(length, 2),
            "rewards": torch.randn(length),
            "dones": torch.zeros(length),
        }
        for length in (11, 12)
    ]
    torch.save({"episodes": episodes}, dataset_path)

    stage0_config = Stage0Config(
        context_length=4, prediction_horizon=3, hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4, adapter_depth=2, adapter_num_heads=4, device="cpu",
    )
    stage0_checkpoint = tmp_path / "stage0.pt"
    torch.save(
        {
            "context_encoder": ContextEncoder(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4, context_length=4).state_dict(),
            "dynamics_adapter": MeanFlowDynamicsAdapter(obs_dim=5, act_dim=2, hidden_dim=32, depth=2, num_heads=4, prediction_horizon=3, num_reward_bins=stage0_config.reward_num_bins).state_dict(),
            "normalization": {},
            "config": stage0_config,
        },
        stage0_checkpoint,
    )
    return DiffusionPretrainConfig(
        experiment_name="diffusion-pretrain-resume-test",
        env_id="test-env",
        init_world_model_checkpoint=stage0_checkpoint,
        dataset_path=dataset_path,
        dataset_id="test-dataset",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        depth=2,
        num_heads=4,
        batch_size=2,
        train_steps=4,
        checkpoint_every=2,
        learning_rate=1e-3,
        device="cpu",
        output_root=tmp_path / "outputs",
        artifact_root=tmp_path / "artifacts",
    )


def _checkpoint_paths(config: DiffusionPretrainConfig) -> tuple[Path, dict[int, Path]]:
    """The final checkpoint and the mid-run checkpoints keyed by step."""
    directory = config.artifact_root / "checkpoints" / "diffusion_pretrain" / config.dataset_id
    (final,) = directory.glob("*.pt")
    mid = {int(path.stem.rsplit("_step", 1)[1]): path for path in (directory / "mid").glob("*.pt")}
    return final, mid


def _optimizer_steps(checkpoint: dict) -> set[float]:
    return {float(state["step"]) for state in checkpoint["optimizer"]["state"].values()}


@pytest.mark.parametrize("source", ["mid", "final"])
def test_diffusion_pretraining_resume_continues_policy_and_optimizer(tmp_path: Path, source: str) -> None:
    config = _resumable_config(tmp_path)
    run_diffusion_pretraining(config)
    final, mid = _checkpoint_paths(config)
    assert sorted(mid) == [2, 4]
    for path, step in ((mid[2], 2), (final, 4)):
        saved = load_torch_artifact(path)
        assert saved["step"] == step
        assert _optimizer_steps(saved) == {float(step)}

    resume_from = mid[2] if source == "mid" else final
    resumed_steps = load_torch_artifact(resume_from)["step"]
    resumed = dataclasses.replace(
        config, resume_from_checkpoint=resume_from, train_steps=6, checkpoint_every=0,
        artifact_root=tmp_path / "resumed",
    )
    run_diffusion_pretraining(resumed)

    saved = load_torch_artifact(_checkpoint_paths(resumed)[0])
    assert resumed_steps == (2 if source == "mid" else 4)
    assert saved["step"] == 6
    # A freshly created optimizer would only count the steps taken after resuming.
    assert _optimizer_steps(saved) == {6.0}


def test_diffusion_pretraining_interrupted_run_can_be_resumed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = dataclasses.replace(_resumable_config(tmp_path), checkpoint_every=0)
    build_batch = diffusion_pretrain.replay_window_to_diffusion_pretrain_batch
    calls: list[int] = []

    def interrupt_on_third_batch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return build_batch(*args, **kwargs)

    monkeypatch.setattr(diffusion_pretrain, "replay_window_to_diffusion_pretrain_batch", interrupt_on_third_batch)
    with pytest.raises(KeyboardInterrupt):
        run_diffusion_pretraining(config)
    final, _ = _checkpoint_paths(config)
    assert load_torch_artifact(final)["step"] == 2

    run_diffusion_pretraining(dataclasses.replace(config, resume_from_checkpoint=final))
    saved = load_torch_artifact(final)
    assert saved["step"] == 4
    assert _optimizer_steps(saved) == {4.0}


@pytest.mark.parametrize(
    "changes, removed_key, error, match",
    [
        ({"train_steps": 2}, None, ValueError, "train_steps"),
        ({"train_steps": 1}, None, ValueError, "train_steps"),
        ({"learning_rate": 5e-4}, None, ValueError, "learning_rate"),
        ({"adam_beta2": 0.999}, None, ValueError, "adam_beta2"),
        ({}, "optimizer", KeyError, "optimizer"),
        ({}, "diffusion_policy", KeyError, "diffusion_policy"),
        ({}, "step", KeyError, "step"),
    ],
)
def test_diffusion_pretraining_resume_refuses_unusable_checkpoints(
    tmp_path: Path, changes: dict, removed_key: str | None, error: type[Exception], match: str
) -> None:
    config = _resumable_config(tmp_path)
    run_diffusion_pretraining(config)
    checkpoint = load_torch_artifact(_checkpoint_paths(config)[1][2])
    if removed_key is not None:
        del checkpoint[removed_key]
    resume_from = tmp_path / "resume.pt"
    torch.save(checkpoint, resume_from)

    refused = dataclasses.replace(
        config, resume_from_checkpoint=resume_from, artifact_root=tmp_path / "resumed", **changes
    )
    with pytest.raises(error, match=match):
        run_diffusion_pretraining(refused)
    assert not refused.artifact_root.exists()


@pytest.mark.parametrize(
    "flags, expected",
    [
        (["--resume-from-checkpoint", "mid/run_step2.pt", "--checkpoint-every", "0"], (Path("mid/run_step2.pt"), 0)),
        ([], (None, DiffusionPretrainConfig().checkpoint_every)),
    ],
)
def test_pretrain_diffusion_script_passes_the_checkpoint_flags(
    monkeypatch: pytest.MonkeyPatch, flags: list[str], expected: tuple[Path | None, int]
) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "pretrain_diffusion.py"
    spec = importlib.util.spec_from_file_location("pretrain_diffusion_script", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    configs: list[DiffusionPretrainConfig] = []
    monkeypatch.setattr(module, "run_diffusion_pretraining", configs.append)
    monkeypatch.setattr(sys, "argv", [
        "pretrain_diffusion.py", "--stage1-world-model-checkpoint", "wm.pt", "--stage1-replay-path", "replay.pt", *flags,
    ])
    module.main()
    assert (configs[0].resume_from_checkpoint, configs[0].checkpoint_every) == expected


def test_diffusion_pretraining_runs_from_stage0_checkpoint(tmp_path: Path) -> None:
    """Stage 1 ablation: source the frozen context encoder directly from a Stage 0
    checkpoint instead of a Stage 1 checkpoint."""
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

    config = DiffusionPretrainConfig(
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
        train_steps=2,
        learning_rate=1e-3,
        device="cpu",
        artifact_root=tmp_path / "artifacts",
    )
    run_diffusion_pretraining(config)

    checkpoint_dir = tmp_path / "artifacts" / "checkpoints" / "diffusion_pretrain" / "test-dataset"
    checkpoint_files = list(checkpoint_dir.glob("*.pt"))
    manifest_files = list(checkpoint_dir.glob("*.json"))
    assert len(checkpoint_files) == 1
    assert len(manifest_files) == 1
    assert "from-stage0=" in checkpoint_files[0].name


def test_diffusion_pretraining_rejects_both_or_neither_world_model_sources(tmp_path: Path) -> None:
    dataset_path = tmp_path / "offline_dataset.pt"

    neither_config = DiffusionPretrainConfig(
        experiment_name="neither-test",
        env_id="test-env",
        dataset_path=dataset_path,
    )
    try:
        run_diffusion_pretraining(neither_config)
        assert False, "expected ValueError when neither world-model checkpoint is set"
    except ValueError:
        pass

    both_config = DiffusionPretrainConfig(
        experiment_name="both-test",
        env_id="test-env",
        stage1_world_model_checkpoint=tmp_path / "stage1.pt",
        init_world_model_checkpoint=tmp_path / "stage0.pt",
        dataset_path=dataset_path,
    )
    try:
        run_diffusion_pretraining(both_config)
        assert False, "expected ValueError when both world-model checkpoints are set"
    except ValueError:
        pass


@pytest.mark.parametrize("sources", [(), ("stage1_replay_path", "dataset_path")], ids=["neither", "both"])
def test_diffusion_pretraining_takes_exactly_one_replay_source(tmp_path: Path, sources: tuple[str, ...]) -> None:
    config = DiffusionPretrainConfig(
        stage1_world_model_checkpoint=tmp_path / "stage1.pt",
        artifact_root=tmp_path / "artifacts",
        **{name: tmp_path / f"{name}.pt" for name in sources},
    )
    with pytest.raises(ValueError, match="exactly one replay source"):
        run_diffusion_pretraining(config)
