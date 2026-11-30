from __future__ import annotations

import dataclasses
from pathlib import Path

import torch

from dipawm.config import Stage0Config
from dipawm.data import load_offline_episodes
from dipawm.trainers import run_stage0


def test_load_offline_episodes_and_run_stage0(tmp_path: Path) -> None:
    dataset_path = tmp_path / "offline_dataset.pt"
    episodes = [
        {
            "states": torch.randn(10, 5),
            "actions": torch.randn(9, 2),
            "rewards": torch.randn(9),
            "dones": torch.zeros(9),
        },
        {
            "states": torch.randn(11, 5),
            "actions": torch.randn(10, 2),
            "rewards": torch.randn(10),
            "dones": torch.zeros(10),
        },
    ]
    torch.save({"episodes": episodes}, dataset_path)

    loaded = load_offline_episodes(dataset_path)
    assert len(loaded) == 2
    assert loaded[0].states.shape == (10, 5)

    config = Stage0Config(
        experiment_name="stage0-test",
        env_id="test-env",
        dataset_id="test-dataset",
        dataset_path=dataset_path,
        seed=0,
        artifact_root=tmp_path / "artifacts",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        batch_size=2,
        train_steps=2,
        learning_rate=1e-3,
        device="cpu",
    )
    run_stage0(config)

    checkpoint_dir = tmp_path / "artifacts" / "checkpoints" / "stage0" / "test-dataset"
    checkpoint_files = list(checkpoint_dir.glob("*.pt"))
    manifest_files = list(checkpoint_dir.glob("*.json"))
    assert len(checkpoint_files) == 1
    assert len(manifest_files) == 1


def test_stage0_checkpoint_and_resume(tmp_path: Path) -> None:
    dataset_path = tmp_path / "offline_dataset.pt"
    torch.save(
        {"episodes": [{
            "states": torch.randn(12, 5),
            "actions": torch.randn(11, 2),
            "rewards": torch.randn(11),
            "dones": torch.zeros(11),
        }]},
        dataset_path,
    )
    config = Stage0Config(
        experiment_name="stage0-resume-test",
        env_id="test-env",
        dataset_id="test-dataset",
        dataset_path=dataset_path,
        seed=0,
        artifact_root=tmp_path / "artifacts",
        output_root=tmp_path / "runs",
        context_length=4,
        prediction_horizon=3,
        hidden_dim=32,
        encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4,
        batch_size=2,
        train_steps=4,
        learning_rate=1e-3,
        wm_ema_tau=0.5,
        checkpoint_every=2,
        log_every=3,  # not a divisor of checkpoint_every: saving must not depend on logging
        device="cpu",
    )
    run_stage0(config)

    resume_dir = tmp_path / "runs" / "stage0-resume-test" / "seed0" / "resume_checkpoints"
    assert sorted(path.name for path in resume_dir.glob("*.pt")) == ["step2.pt", "step4.pt"]
    mid = torch.load(resume_dir / "step2.pt", map_location="cpu", weights_only=False)

    # Resuming with nothing left to train writes the restored weights straight back out.
    run_stage0(dataclasses.replace(
        config,
        train_steps=2,
        artifact_root=tmp_path / "restored",
        resume_from_checkpoint=resume_dir / "step2.pt",
    ))
    restored_path = next((tmp_path / "restored" / "checkpoints" / "stage0" / "test-dataset").glob("*.pt"))
    restored = torch.load(restored_path, map_location="cpu", weights_only=False)
    for saved_key, restored_key in (("context_encoder", "context_encoder"), ("dynamics_adapter_ema", "dynamics_adapter")):
        for name, tensor in mid[saved_key].items():
            assert torch.equal(restored[restored_key][name], tensor), f"{saved_key}.{name} was not restored"

    # Continuing from step 2 trains only the two remaining steps, with the optimizer state carried over.
    run_stage0(dataclasses.replace(
        config,
        output_root=tmp_path / "resumed_runs",
        resume_from_checkpoint=resume_dir / "step2.pt",
    ))
    resumed_dir = tmp_path / "resumed_runs" / "stage0-resume-test" / "seed0" / "resume_checkpoints"
    assert sorted(path.name for path in resumed_dir.glob("*.pt")) == ["step4.pt"]
    resumed = torch.load(resumed_dir / "step4.pt", map_location="cpu", weights_only=False)
    assert resumed["step"] == 4
    assert max(int(state["step"]) for state in resumed["optimizer"]["state"].values()) == 4
