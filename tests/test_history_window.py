"""Training, acting and value pretraining must encode the same history window."""
from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from dipawm.config import Stage0Config, Stage0GaussianWarmstartConfig
from dipawm.data import ContextTransitionReplayBuffer, Normalization
from dipawm.data.replay import Episode, EpisodeReplayBuffer
from dipawm.envs import GymEnv
from dipawm.models.context import ContextEncoder
from dipawm.models.dsrl import DsrlActor
from dipawm.models.policy import DiffusionPolicy, GaussianPolicy
from dipawm.rollout import collect_diffusion_policy_episode, collect_gaussian_policy_episode
from dipawm.rollout.dsrl import collect_context_dsrl_episode
from dipawm.symlog import symexp, symlog
from dipawm.trainers.stage0_warmstart import run_stage0_warmstart
from dipawm.utils.artifacts import build_stage0_models_from_config

OBS_DIM, ACT_DIM, CONTEXT_LENGTH, EPISODE_LENGTH = 3, 2, 4, 6


class _CountingEnv(gym.Env):
    """Every state component equals 1 + the step index, so a state names its step.

    States start at 1, not 0, so that padding is distinguishable from a state.
    """

    metadata = {"render_modes": []}

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(low=-100.0, high=100.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32)
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.states = [np.full(OBS_DIM, 1.0, dtype=np.float32)]
        self.actions = []
        return self.states[0], {}

    def step(self, action):
        self.actions.append(np.asarray(action, dtype=np.float32).copy())
        self.states.append(np.full(OBS_DIM, 1.0 + len(self.actions), dtype=np.float32))
        terminated = len(self.actions) >= EPISODE_LENGTH
        return self.states[-1], 0.0, terminated, False, {}

    def episode(self) -> Episode:
        return Episode(
            states=torch.from_numpy(np.stack(self.states)),
            actions=torch.from_numpy(np.stack(self.actions)),
            rewards=torch.zeros(len(self.actions)),
            dones=torch.zeros(len(self.actions)),
        )


def _replay_window(episode: Episode, t: int):
    return EpisodeReplayBuffer(context_length=CONTEXT_LENGTH, prediction_horizon=1)._build_window(episode, t)


def _assert_encoded_like_replay(states, actions, action_mask, episode: Episode) -> int:
    """Check one encoder input (normalized states) and return the step it ends at."""
    t = int(round(float(symexp(states[-1, 0])))) - 1
    expected = _replay_window(episode, t)
    torch.testing.assert_close(states, symlog(expected.history_states))
    torch.testing.assert_close(actions, expected.history_actions)
    assert torch.equal(action_mask, expected.history_action_mask), f"step {t}"
    return t


@pytest.fixture
def encoder_calls(monkeypatch):
    calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    original = ContextEncoder.forward

    def recording_forward(self, history_states, history_actions, history_action_mask=None):
        calls.append((history_states.clone(), history_actions.clone(), history_action_mask.clone()))
        return original(self, history_states, history_actions, history_action_mask)

    monkeypatch.setattr(ContextEncoder, "forward", recording_forward)
    return calls


def _small_encoder(pooling_mode: str = "last") -> ContextEncoder:
    return ContextEncoder(
        obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden_dim=32, depth=2, num_heads=4,
        context_length=CONTEXT_LENGTH, pooling_mode=pooling_mode,
    ).eval()


def test_gaussian_collection_encodes_replay_windows(encoder_calls) -> None:
    torch.manual_seed(0)
    episode = collect_gaussian_policy_episode(
        env=GymEnv(_CountingEnv()),
        context_encoder=_small_encoder(),
        gaussian_policy=GaussianPolicy(obs_dim=OBS_DIM, hidden_dim=32, act_dim=ACT_DIM),
        normalization=Normalization(),
        context_length=CONTEXT_LENGTH,
        device=torch.device("cpu"),
    )
    steps = [_assert_encoded_like_replay(s[0], a[0], m[0], episode) for s, a, m in encoder_calls]
    assert steps == list(range(EPISODE_LENGTH))


def test_diffusion_collection_encodes_replay_windows(encoder_calls) -> None:
    torch.manual_seed(0)
    episode = collect_diffusion_policy_episode(
        env=GymEnv(_CountingEnv()),
        context_encoder=_small_encoder(),
        diffusion_policy=DiffusionPolicy(obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden_dim=32, depth=2, num_heads=4),
        normalization=Normalization(),
        context_length=CONTEXT_LENGTH,
        action_horizon=3,
        num_policy_flow_steps=2,
        device=torch.device("cpu"),
    )
    steps = [_assert_encoded_like_replay(s[0], a[0], m[0], episode) for s, a, m in encoder_calls]
    assert steps == [0, 3]


def test_dsrl_collection_stores_replay_windows() -> None:
    torch.manual_seed(0)
    env = _CountingEnv()
    buffer = ContextTransitionReplayBuffer(
        capacity=8, context_length=CONTEXT_LENGTH, obs_dim=OBS_DIM, act_dim=ACT_DIM, noise_dim=3 * ACT_DIM
    )
    collect_context_dsrl_episode(
        env=GymEnv(env),
        context_encoder=_small_encoder(),
        diffusion_policy=DiffusionPolicy(obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden_dim=32, depth=2, num_heads=4),
        actor=DsrlActor(feature_dim=OBS_DIM + 32, action_horizon=3, act_dim=ACT_DIM, hidden_dim=32),
        normalization=Normalization(),
        buffer=buffer,
        context_length=CONTEXT_LENGTH,
        action_horizon=3,
        num_policy_flow_steps=2,
        gamma=0.99,
        device="cpu",
    )
    episode = env.episode()
    assert len(buffer) == 2

    for index, t in enumerate([0, 3]):
        expected = _replay_window(episode, t)
        torch.testing.assert_close(torch.from_numpy(buffer._h_states[index]), expected.history_states)
        torch.testing.assert_close(torch.from_numpy(buffer._h_actions[index]), expected.history_actions)
        assert torch.equal(torch.from_numpy(buffer._h_act_mask[index]), expected.history_action_mask)

    expected = _replay_window(episode, 3)
    torch.testing.assert_close(torch.from_numpy(buffer._nh_states[0]), expected.history_states)
    torch.testing.assert_close(torch.from_numpy(buffer._nh_actions[0]), expected.history_actions)
    assert torch.equal(torch.from_numpy(buffer._nh_act_mask[0]), expected.history_action_mask)
    # The last next-window ends at the final state, which has no replay window.
    torch.testing.assert_close(torch.from_numpy(buffer._nh_states[1]), episode.states[-CONTEXT_LENGTH:])


def test_value_pretraining_windows_end_at_the_current_state(encoder_calls, tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.pt"
    states = torch.arange(1, EPISODE_LENGTH + 2, dtype=torch.float32).unsqueeze(-1).repeat(1, OBS_DIM)
    episode = Episode(
        states=states,
        actions=torch.rand(EPISODE_LENGTH, ACT_DIM),
        rewards=torch.ones(EPISODE_LENGTH),
        dones=torch.zeros(EPISODE_LENGTH),
    )
    torch.save(
        {"episodes": [{"states": episode.states, "actions": episode.actions,
                       "rewards": episode.rewards, "dones": episode.dones}]},
        dataset_path,
    )

    stage0_config = Stage0Config(
        experiment_name="stage0-test", env_id="test-env", context_length=CONTEXT_LENGTH,
        prediction_horizon=2, hidden_dim=32, encoder_depth=2, encoder_num_heads=4,
        adapter_depth=2, adapter_num_heads=4, device="cpu",
    )
    encoder, dynamics = build_stage0_models_from_config(stage0_config, obs_dim=OBS_DIM, act_dim=ACT_DIM)
    checkpoint_path = tmp_path / "stage0.pt"
    torch.save(
        {"context_encoder": encoder.state_dict(), "dynamics_adapter": dynamics.state_dict(),
         "normalization": Normalization().state_dict(), "config": stage0_config},
        checkpoint_path,
    )

    run_stage0_warmstart(Stage0GaussianWarmstartConfig(
        experiment_name="warmstart-test", env_id="test-env", dataset_id="test-dataset",
        dataset_path=dataset_path, init_world_model_checkpoint=checkpoint_path,
        artifact_root=tmp_path / "artifacts", output_root=tmp_path / "runs",
        batch_size=EPISODE_LENGTH, train_steps=1, value_train_steps=1, eval_episodes=0,
        device="cpu",
    ))

    # First call fills the behaviour-cloning cache, second the value cache.
    assert len(encoder_calls) == 2
    history_states, history_actions, action_masks = encoder_calls[1]
    steps = [
        _assert_encoded_like_replay(history_states[i], history_actions[i], action_masks[i], episode)
        for i in range(history_states.shape[0])
    ]
    assert sorted(steps) == list(range(EPISODE_LENGTH))


def _window_with_two_padding_slots():
    states = torch.randn(2, CONTEXT_LENGTH, OBS_DIM)
    actions = torch.rand(2, CONTEXT_LENGTH, ACT_DIM)
    action_mask = torch.zeros(2, CONTEXT_LENGTH, dtype=torch.bool)
    action_mask[:, 2] = True  # slots 2 and 3 hold states, slots 0 and 1 are padding
    return states, actions, action_mask


@pytest.mark.parametrize("pooling_mode", ["last", "mean"])
def test_padding_slots_do_not_change_the_encoding(pooling_mode: str) -> None:
    torch.manual_seed(0)
    encoder = _small_encoder(pooling_mode)
    states, actions, action_mask = _window_with_two_padding_slots()

    with torch.no_grad():
        padded = encoder(states, actions, history_action_mask=action_mask)
        unpadded = encoder(states[:, 2:], actions[:, 2:], history_action_mask=action_mask[:, 2:])

    torch.testing.assert_close(padded.tokens[:, 2:], unpadded.tokens, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(padded.pooled, unpadded.pooled, rtol=1e-5, atol=1e-5)


def test_mean_pooling_averages_every_state_including_the_newest() -> None:
    torch.manual_seed(0)
    encoder = _small_encoder("mean")
    states, actions, action_mask = _window_with_two_padding_slots()

    with torch.no_grad():
        encoding = encoder(states, actions, history_action_mask=action_mask)

    torch.testing.assert_close(encoding.pooled, encoding.tokens[:, 2:].mean(dim=1))


@pytest.mark.parametrize("pooling_mode", ["last", "mean"])
def test_first_step_window_has_finite_outputs_and_gradients(pooling_mode: str) -> None:
    torch.manual_seed(0)
    encoder = _small_encoder(pooling_mode)
    states = torch.zeros(2, CONTEXT_LENGTH, OBS_DIM)
    states[:, -1] = torch.randn(2, OBS_DIM)
    actions = torch.zeros(2, CONTEXT_LENGTH, ACT_DIM)
    action_mask = torch.zeros(2, CONTEXT_LENGTH, dtype=torch.bool)

    encoding = encoder(states, actions, history_action_mask=action_mask)
    encoding.pooled.sum().backward()

    assert torch.isfinite(encoding.tokens).all()
    assert all(torch.isfinite(p.grad).all() for p in encoder.parameters() if p.grad is not None)
