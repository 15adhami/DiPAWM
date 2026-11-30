"""Real-env transitions record how much of the next state's value each one keeps."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from dipawm.config import BaselineFpoConfig, GaussianSACConfig
from dipawm.data import ContextTransitionReplayBuffer, Normalization, TransitionReplayBuffer
from dipawm.data.transition_buffer import ContextTransitionSample, TransitionSample
from dipawm.envs import GymEnv
from dipawm.models.context import ContextEncoder
from dipawm.models.dsrl import DsrlActor, DsrlCritic
from dipawm.models.policy import DiffusionPolicy
from dipawm.models.policy.baseline_flow import BaselineFlowPolicy
from dipawm.rollout.baseline_fpo import collect_baseline_fpo_episode
from dipawm.rollout.dsrl import collect_baseline_dsrl_episode, collect_context_dsrl_episode
from dipawm.trainers import gaussian_direct_sac, run_baseline_fpo
from dipawm.trainers.baselines.dsrl import BaselineDsrlTrainer
from dipawm.trainers.baselines.fpo import BaselineFpoTrainer
from dipawm.trainers.stage2_dsrl import Stage2DsrlTrainer

OBS_DIM = 3
ACT_DIM = 2
CHUNK = 3
GAMMA = 0.5


class _EndingEnv(gym.Env):
    """Reward 1 per step; ends after `length` steps by termination or by time limit."""

    metadata = {"render_modes": []}

    def __init__(self, length: int, terminates: bool) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(-100.0, 100.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self.length = length
        self.terminates = terminates
        self._step = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step = 0
        return np.zeros(OBS_DIM, dtype=np.float32), {}

    def step(self, action):
        self._step += 1
        ended = self._step >= self.length
        obs = np.full(OBS_DIM, 0.1 * self._step, dtype=np.float32)
        return obs, 1.0, ended and self.terminates, ended and not self.terminates, {}


def _small_flow_policy() -> BaselineFlowPolicy:
    return BaselineFlowPolicy(
        obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden_dim=32, depth=1, num_heads=4, action_horizon=CHUNK
    )


def _stored(buffer, episode_return: float):
    return buffer._rewards[: len(buffer), 0], buffer._discounts[: len(buffer), 0], episode_return


def _collect_baseline_dsrl(env: GymEnv, max_steps: int | None):
    buffer = TransitionReplayBuffer(capacity=8, obs_dim=OBS_DIM, noise_dim=CHUNK * ACT_DIM)
    episode_return = collect_baseline_dsrl_episode(
        env=env,
        policy=_small_flow_policy(),
        actor=DsrlActor(feature_dim=OBS_DIM, action_horizon=CHUNK, act_dim=ACT_DIM, hidden_dim=32),
        normalization=Normalization(),
        buffer=buffer,
        action_horizon=CHUNK,
        num_policy_flow_steps=2,
        gamma=GAMMA,
        device="cpu",
        max_steps=max_steps,
    )
    return _stored(buffer, episode_return)


def _small_encoder() -> ContextEncoder:
    return ContextEncoder(
        obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden_dim=32, depth=2, num_heads=4, context_length=4
    ).eval()


def _collect_context_dsrl(env: GymEnv, max_steps: int | None):
    buffer = ContextTransitionReplayBuffer(
        capacity=8, context_length=4, obs_dim=OBS_DIM, act_dim=ACT_DIM, noise_dim=CHUNK * ACT_DIM
    )
    episode_return = collect_context_dsrl_episode(
        env=env,
        context_encoder=_small_encoder(),
        diffusion_policy=DiffusionPolicy(obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden_dim=32, depth=2, num_heads=4),
        actor=DsrlActor(feature_dim=OBS_DIM + 32, action_horizon=CHUNK, act_dim=ACT_DIM, hidden_dim=32),
        normalization=Normalization(),
        buffer=buffer,
        context_length=4,
        action_horizon=CHUNK,
        num_policy_flow_steps=2,
        gamma=GAMMA,
        device="cpu",
        max_steps=max_steps,
    )
    return _stored(buffer, episode_return)


def _collect_baseline_fpo(env: GymEnv, max_steps: int | None):
    episode = collect_baseline_fpo_episode(
        env=env,
        policy=_small_flow_policy(),
        normalization=Normalization(),
        action_horizon=CHUNK,
        fpo_samples=2,
        num_policy_flow_steps=2,
        gamma=GAMMA,
        device="cpu",
        max_steps=max_steps,
    )
    return episode.chunk_rewards.numpy(), episode.discounts.numpy(), episode.episode_return


@pytest.mark.parametrize("collect", [_collect_baseline_dsrl, _collect_context_dsrl, _collect_baseline_fpo])
@pytest.mark.parametrize(
    "length, terminates, max_steps, rewards, discounts, episode_return",
    [
        # The second chunk is cut after 2 of its 3 steps.
        (5, True, None, [1.75, 1.5], [0.125, 0.0], 5.0),
        (5, False, None, [1.75, 1.5], [0.125, 0.25], 5.0),
        # Cut after 1 step by the collector's own step limit.
        (100, False, 4, [1.75, 1.0], [0.125, 0.5], 4.0),
        # Termination on the last step of a full chunk.
        (6, True, None, [1.75, 1.75], [0.125, 0.0], 6.0),
    ],
)
def test_chunk_collectors_record_the_bootstrap_discount(
    collect, length, terminates, max_steps, rewards, discounts, episode_return
) -> None:
    torch.manual_seed(0)
    got_rewards, got_discounts, got_return = collect(GymEnv(_EndingEnv(length, terminates)), max_steps)
    assert got_discounts.shape == (len(discounts),)
    np.testing.assert_allclose(got_rewards, rewards)
    np.testing.assert_allclose(got_discounts, discounts)
    assert got_return == episode_return


class _ConstantCritic(DsrlCritic):
    def q_min(self, features: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return torch.full((features.shape[0], 1), 2.0)


@pytest.mark.parametrize("with_context", [False, True])
def test_dsrl_critic_target_is_reward_plus_discounted_next_value(with_context: bool, monkeypatch) -> None:
    torch.manual_seed(0)
    feature_dim = OBS_DIM + 32 if with_context else OBS_DIM
    actor = DsrlActor(feature_dim=feature_dim, action_horizon=CHUNK, act_dim=ACT_DIM, hidden_dim=32)
    critic = DsrlCritic(feature_dim=feature_dim, noise_dim=CHUNK * ACT_DIM, hidden_dim=32)
    log_alpha = torch.tensor([-100.0], requires_grad=True)  # entropy term effectively off
    shared = dict(
        actor=actor,
        critic=critic,
        target_critic=_ConstantCritic(feature_dim=feature_dim, noise_dim=CHUNK * ACT_DIM, hidden_dim=32),
        normalization=Normalization(),
        log_alpha=log_alpha,
        actor_optimizer=torch.optim.AdamW(actor.parameters()),
        critic_optimizer=torch.optim.AdamW(critic.parameters()),
        alpha_optimizer=torch.optim.AdamW([log_alpha]),
    )
    common = dict(
        noises=torch.zeros(2, CHUNK * ACT_DIM),
        rewards=torch.tensor([[1.0], [1.0]]),
        discounts=torch.tensor([[0.0], [0.25]]),
    )
    states = torch.zeros(2, OBS_DIM)
    if with_context:
        trainer = Stage2DsrlTrainer(context_encoder=_small_encoder(), **shared)
        history = dict(
            history_states=torch.zeros(2, 4, OBS_DIM),
            history_actions=torch.zeros(2, 4, ACT_DIM),
            history_action_mask=torch.ones(2, 4, dtype=torch.bool),
        )
        batch = ContextTransitionSample(
            **history, **{f"next_{name}": value for name, value in history.items()},
            current_states=states, next_current_states=states, **common,
        )
    else:
        trainer = BaselineDsrlTrainer(**shared)
        batch = TransitionSample(states=states, next_states=states, **common)

    targets: list[torch.Tensor] = []
    mse_loss = torch.nn.functional.mse_loss

    def recording_mse_loss(prediction, target, *args, **kwargs):
        targets.append(target)
        return mse_loss(prediction, target, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "mse_loss", recording_mse_loss)
    trainer.update(batch)

    assert len(targets) == 2
    for target in targets:
        torch.testing.assert_close(target, torch.tensor([[1.0], [1.5]]))


@pytest.mark.parametrize("terminates, ending_discount", [(True, 0.0), (False, GAMMA)])
def test_direct_sac_stores_the_bootstrap_discount(
    terminates: bool, ending_discount: float, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        gaussian_direct_sac, "make_gym_env", lambda env_id: GymEnv(_EndingEnv(3, terminates))
    )
    built: list = []

    class _RecordedBuffer(TransitionReplayBuffer):
        def __init__(self, **kwargs) -> None:
            super().__init__(**kwargs)
            built.append(self)

    monkeypatch.setattr(gaussian_direct_sac, "TransitionReplayBuffer", _RecordedBuffer)
    gaussian_direct_sac.run_gaussian_direct_sac(
        GaussianSACConfig(
            env_id="tiny", train_steps=6, warmup_steps=3, batch_size=2, hidden_dim=32, gamma=GAMMA,
            device="cpu", artifact_root=tmp_path / "artifacts", output_root=tmp_path / "runs",
        )
    )

    (buffer,) = built
    np.testing.assert_allclose(buffer._discounts[:6, 0], 2 * [GAMMA, GAMMA, ending_discount])


class _ConstantValue(torch.nn.Module):
    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return torch.full((states.shape[0], 1), 2.0)


def test_baseline_fpo_value_target_is_reward_plus_discounted_next_value() -> None:
    torch.manual_seed(0)
    # Two chunks: the first runs in full, the second is cut by a time limit after 2 steps.
    episode = collect_baseline_fpo_episode(
        env=GymEnv(_EndingEnv(5, terminates=False)), policy=_small_flow_policy(), normalization=Normalization(),
        action_horizon=CHUNK, fpo_samples=2, num_policy_flow_steps=2, gamma=GAMMA, device="cpu",
    )
    trainer = BaselineFpoTrainer(
        policy=torch.nn.Identity(), value_model=_ConstantValue(), policy_optimizer=None, value_optimizer=None
    )
    batch = trainer.annotate_rollout(episode)
    torch.testing.assert_close(batch.value_targets, torch.tensor([[1.75 + 0.125 * 2.0], [1.5 + 0.25 * 2.0]]))


def test_baseline_fpo_logs_the_undiscounted_return(tmp_path: Path, capsys) -> None:
    dataset = tmp_path / "tiny.pt"
    torch.save(
        {"episodes": [dict(states=torch.zeros(5, OBS_DIM), actions=torch.zeros(4, ACT_DIM),
                           rewards=torch.zeros(4), dones=torch.zeros(4))]},
        dataset,
    )
    run_baseline_fpo(
        BaselineFpoConfig(
            dataset_path=dataset, env_id="tiny", hidden_dim=32, depth=1, num_heads=4, train_steps=1,
            action_horizon=CHUNK, fpo_samples=2, num_policy_flow_steps=2, episodes_per_step=2, gamma=GAMMA,
            device="cpu", artifact_root=tmp_path / "artifacts", output_root=tmp_path / "runs",
        ),
        env=GymEnv(_EndingEnv(5, terminates=False)),
    )
    assert "mean_return=5.00" in capsys.readouterr().out
