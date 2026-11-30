"""Device selection and checkpoint resume: resumed runs continue where they stopped, and
runs fail loudly instead of falling back to the CPU or resuming with missing state."""

from __future__ import annotations

import dataclasses
import importlib.util
import shutil
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from dipawm.config import Stage0Config, Stage1Config, Stage2Config
from dipawm.envs import GymEnv
from dipawm.trainers import run_stage0, run_stage1, run_stage2_fpo
from dipawm.trainers.stage1 import Stage1Trainer
from dipawm.trainers.stage2_fpo import Stage2FpoTrainer
from dipawm.utils import resolve_device


class _TinyEnv(gym.Env):
    metadata = {"render_modes": []}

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
        return obs, float(action.sum()), self._step >= 6, False, {}


def _small_run(root: Path) -> dict:
    return dict(
        env_id="tiny", batch_size=2, train_steps=2, checkpoint_every=8, warmup_transitions=10, warmup_wm_steps=0,
        context_length=4, prediction_horizon=3, hidden_dim=32, encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4, imagination_batch_size=2, imagination_sampling_schedule=[1.0, 0.0],
        device="cpu", artifact_root=root / "artifacts", output_root=root / "runs",
    )


def _first_mid_checkpoint(artifact_root: Path, stage: str) -> Path:
    candidates = artifact_root.glob(f"checkpoints/{stage}*/**/mid/*_step*.pt")
    return sorted(path for path in candidates if not path.stem.endswith("_replay"))[0]


def _final_checkpoint(artifact_root: Path, stage: str) -> Path:
    candidates = artifact_root.glob(f"checkpoints/{stage}*/*/*.pt")
    (checkpoint,) = [path for path in candidates if not path.stem.endswith("_replay")]
    return checkpoint


def _load(checkpoint: Path) -> dict:
    return torch.load(checkpoint, map_location="cpu", weights_only=False)


def _replay_path(checkpoint: Path) -> Path:
    return checkpoint.with_stem(checkpoint.stem + "_replay")


@pytest.fixture(scope="module")
def stage1_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Stage1Config, Path]:
    root = tmp_path_factory.mktemp("stage1")
    config = Stage1Config(
        experiment_name="strict-s1", env_steps_per_train_step=8, imagination_horizon=2, **_small_run(root)
    )
    run_stage1(config, env=GymEnv(_TinyEnv()))
    return config, _first_mid_checkpoint(config.artifact_root, "stage1")


@pytest.fixture(scope="module")
def stage2_run(stage1_run, tmp_path_factory: pytest.TempPathFactory) -> tuple[Stage2Config, Path]:
    stage1_config, _ = stage1_run
    root = tmp_path_factory.mktemp("stage2")
    finals = [path for path in stage1_config.artifact_root.glob("checkpoints/stage1/*/*.pt")]
    stage1_checkpoint = next(path for path in finals if not path.stem.endswith("_replay"))
    config = Stage2Config(
        experiment_name="strict-s2", stage1_world_model_checkpoint=stage1_checkpoint,
        stage1_replay_path=_replay_path(stage1_checkpoint), chunk_size=3, imagination_chunks=2,
        actor_minibatch_size=2, real_chunks_per_train_step=3, num_policy_flow_steps=2, fpo_samples=2,
        policy_depth=2, policy_num_heads=4, **_small_run(root),
    )
    run_stage2_fpo(config, env=GymEnv(_TinyEnv()))
    return config, _first_mid_checkpoint(config.artifact_root, "stage2")


def _copy_checkpoint(checkpoint: Path, destination: Path, *, drop_key: str | None = None, with_replay: bool = True) -> Path:
    copied = destination / checkpoint.name
    if drop_key is None:
        shutil.copy(checkpoint, copied)
    else:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        del payload[drop_key]
        torch.save(payload, copied)
    if with_replay:
        shutil.copy(_replay_path(checkpoint), _replay_path(copied))
    return copied


def _resume(runner, config, checkpoint: Path, tmp_path: Path, *, env: gym.Env | None = None, **changes) -> Path:
    """Resume into tmp_path and return the artifact folder the resumed run writes to."""
    resumed = dataclasses.replace(
        config, resume_from_checkpoint=checkpoint,
        artifact_root=tmp_path / "artifacts", output_root=tmp_path / "runs", **changes,
    )
    runner(resumed, env=GymEnv(env or _TinyEnv()))
    return resumed.artifact_root


class _CountingEnv(_TinyEnv):
    """Counts real env steps, optionally interrupting the run on one of them."""

    def __init__(self, interrupt_on_step: int | None = None) -> None:
        super().__init__()
        self.total_steps = 0
        self._interrupt_on_step = interrupt_on_step

    def step(self, action):
        if self.total_steps + 1 == self._interrupt_on_step:
            raise KeyboardInterrupt
        self.total_steps += 1
        return super().step(action)


SHARED_RESUME_KEYS = [
    "step", "value_target_model", "env_steps", "world_model_optimizer", "policy_optimizer", "value_optimizer",
    "return_range_ema",
]


def test_stage1_resumes_from_a_complete_checkpoint(stage1_run, tmp_path: Path) -> None:
    config, checkpoint = stage1_run
    _resume(run_stage1, config, _copy_checkpoint(checkpoint, tmp_path), tmp_path)


def test_stage1_resume_requires_the_replay_buffer(stage1_run, tmp_path: Path) -> None:
    config, checkpoint = stage1_run
    copied = _copy_checkpoint(checkpoint, tmp_path, with_replay=False)
    with pytest.raises(FileNotFoundError, match="_replay"):
        _resume(run_stage1, config, copied, tmp_path)


@pytest.mark.parametrize("key", SHARED_RESUME_KEYS + ["dynamics_adapter_ema"])
def test_stage1_resume_requires_every_saved_entry(stage1_run, tmp_path: Path, key: str) -> None:
    config, checkpoint = stage1_run
    copied = _copy_checkpoint(checkpoint, tmp_path, drop_key=key)
    with pytest.raises(KeyError, match=key):
        _resume(run_stage1, config, copied, tmp_path)


def test_stage2_resumes_from_a_complete_checkpoint(stage2_run, tmp_path: Path) -> None:
    config, checkpoint = stage2_run
    _resume(run_stage2_fpo, config, _copy_checkpoint(checkpoint, tmp_path), tmp_path)


def test_stage2_resume_requires_the_replay_buffer(stage2_run, tmp_path: Path) -> None:
    config, checkpoint = stage2_run
    copied = _copy_checkpoint(checkpoint, tmp_path, with_replay=False)
    with pytest.raises(FileNotFoundError, match="_replay"):
        _resume(run_stage2_fpo, config, copied, tmp_path)


@pytest.mark.parametrize("key", SHARED_RESUME_KEYS + ["context_drift_cumulative"])
def test_stage2_resume_requires_every_saved_entry(stage2_run, tmp_path: Path, key: str) -> None:
    config, checkpoint = stage2_run
    copied = _copy_checkpoint(checkpoint, tmp_path, drop_key=key)
    with pytest.raises(KeyError, match=key):
        _resume(run_stage2_fpo, config, copied, tmp_path)


# Per stage: the runner, the trainer class, the module fixture, and how many real env steps
# one training iteration takes with that fixture's config and _TinyEnv's 6-step episodes.
STAGES = [
    pytest.param(run_stage1, Stage1Trainer, "stage1_run", 8, id="stage1"),
    pytest.param(run_stage2_fpo, Stage2FpoTrainer, "stage2_run", 9, id="stage2"),
]


@pytest.mark.parametrize("runner, trainer_class, fixture, steps_per_iteration", STAGES)
def test_final_checkpoint_matches_mid_checkpoints_and_can_be_resumed(
    request: pytest.FixtureRequest, runner, trainer_class, fixture: str, steps_per_iteration: int, tmp_path: Path
) -> None:
    config, mid = request.getfixturevalue(fixture)
    stage = fixture.removesuffix("_run")
    final = _final_checkpoint(config.artifact_root, stage)
    saved = _load(final)
    assert saved["step"] == config.train_steps
    assert set(saved) == set(_load(mid)) | {"metrics"}

    artifact_root = _resume(
        runner, config, _copy_checkpoint(final, tmp_path), tmp_path, train_steps=config.train_steps + 1
    )
    continued = _load(_final_checkpoint(artifact_root, stage))
    assert continued["step"] == config.train_steps + 1
    assert continued["env_steps"] == saved["env_steps"] + steps_per_iteration


@pytest.mark.parametrize("runner, trainer_class, fixture, steps_per_iteration", STAGES)
def test_interrupted_run_saves_the_number_of_completed_iterations(
    request: pytest.FixtureRequest, runner, trainer_class, fixture: str, steps_per_iteration: int, tmp_path: Path
) -> None:
    config, _ = request.getfixturevalue(fixture)
    interrupted = dataclasses.replace(
        config, artifact_root=tmp_path / "artifacts", output_root=tmp_path / "runs"
    )
    warmup_steps = 12  # two 6-step episodes reach warmup_transitions=10
    env = _CountingEnv(interrupt_on_step=warmup_steps + steps_per_iteration + 3)
    with pytest.raises(KeyboardInterrupt):
        runner(interrupted, env=GymEnv(env))

    saved = _load(_final_checkpoint(interrupted.artifact_root, fixture.removesuffix("_run")))
    assert saved["step"] == 1
    assert saved["env_steps"] == steps_per_iteration + 2


@pytest.mark.parametrize("runner, trainer_class, fixture, steps_per_iteration", STAGES)
def test_resume_skips_both_warmup_phases(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch,
    runner, trainer_class, fixture: str, steps_per_iteration: int, tmp_path: Path,
) -> None:
    config, checkpoint = request.getfixturevalue(fixture)
    assert _load(checkpoint)["step"] == config.train_steps - 1
    world_model_updates = []
    original_update = trainer_class.update_world_model

    def counting_update(self, batch):
        world_model_updates.append(None)
        return original_update(self, batch)

    monkeypatch.setattr(trainer_class, "update_world_model", counting_update)
    env = _CountingEnv()
    _resume(runner, config, _copy_checkpoint(checkpoint, tmp_path), tmp_path, env=env, warmup_wm_steps=5)

    # Exactly the one remaining training iteration, with nothing from either warmup phase.
    assert env.total_steps == steps_per_iteration
    assert len(world_model_updates) == config.wm_updates_per_step


@pytest.mark.parametrize("runner, trainer_class, fixture, steps_per_iteration", STAGES)
@pytest.mark.parametrize("steps_short", [0, 1])
def test_resume_refuses_a_checkpoint_with_nothing_left_to_train(
    request: pytest.FixtureRequest, runner, trainer_class, fixture: str, steps_per_iteration: int,
    steps_short: int, tmp_path: Path,
) -> None:
    config, _ = request.getfixturevalue(fixture)
    final = _final_checkpoint(config.artifact_root, fixture.removesuffix("_run"))
    with pytest.raises(ValueError, match="train_steps"):
        _resume(
            runner, config, _copy_checkpoint(final, tmp_path), tmp_path,
            train_steps=config.train_steps - steps_short,
        )
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize("flag, expected", [(["--resume-from-checkpoint", "mid/run_step2.pt"], Path("mid/run_step2.pt")), ([], None)])
def test_train_stage2_script_passes_the_resume_checkpoint(
    monkeypatch: pytest.MonkeyPatch, flag: list[str], expected: Path | None
) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_stage2.py"
    spec = importlib.util.spec_from_file_location("train_stage2_script", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    configs: list[Stage2Config] = []
    monkeypatch.setattr(module, "run_stage2_fpo", configs.append)
    monkeypatch.setattr(sys, "argv", [
        "train_stage2.py", "--stage1-world-model-checkpoint", "wm.pt", "--stage1-replay-path", "replay.pt", *flag,
    ])
    module.main()
    assert configs[0].resume_from_checkpoint == expected


@pytest.mark.parametrize("requested", ["cuda", "cuda:0"])
def test_resolve_device_refuses_unavailable_cuda(monkeypatch: pytest.MonkeyPatch, requested: str) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        resolve_device(requested)
    assert resolve_device("cpu") == torch.device("cpu")


def test_resolve_device_checks_the_cuda_index(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert resolve_device("cuda") == torch.device("cuda")
    assert resolve_device("cuda:0") == torch.device("cuda:0")
    with pytest.raises(RuntimeError, match="only 1 CUDA device"):
        resolve_device("cuda:1")


def test_trainer_stops_before_loading_data_when_cuda_is_unavailable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = Stage0Config(dataset_path=tmp_path / "never_read.pt", device="cuda", artifact_root=tmp_path / "artifacts")
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        run_stage0(config)
