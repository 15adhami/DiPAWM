from __future__ import annotations

import torch

from dipawm.data import Normalization
from dipawm.data.replay import EpisodeReplayBuffer
from dipawm.models.context import ContextEncoder
from dipawm.models.dynamics import MeanFlowDynamicsAdapter
from dipawm.models.policy import GaussianPolicy
from dipawm.rollout import imagine_rollout, update_history_window


def test_sliding_the_window_matches_the_replay_window_at_the_next_step() -> None:
    # Starts at episode step 0, so most windows contain padding.
    length, obs_dim, act_dim = 6, 3, 2
    replay = EpisodeReplayBuffer(context_length=4, prediction_horizon=1)
    replay.add_episode(
        states=torch.randn(length + 1, obs_dim),
        actions=torch.randn(length, act_dim),
        rewards=torch.zeros(length),
        dones=torch.zeros(length),
    )
    episode = replay._episodes[0]

    for t in range(length - 1):
        window = replay._build_window(episode, t)
        expected = replay._build_window(episode, t + 1)
        states, actions, action_mask = update_history_window(
            history_states=window.history_states.unsqueeze(0),
            history_actions=window.history_actions.unsqueeze(0),
            history_action_mask=window.history_action_mask.unsqueeze(0),
            action=episode.actions[t : t + 1],
            next_state=episode.states[t + 1 : t + 2],
        )
        torch.testing.assert_close(states[0], expected.history_states)
        torch.testing.assert_close(actions[0], expected.history_actions)
        assert torch.equal(action_mask[0], expected.history_action_mask), f"step {t}"


def test_imagined_context_is_the_full_encoding_of_the_slid_window() -> None:
    torch.manual_seed(0)
    batch_size, context_length, obs_dim, act_dim, horizon = 3, 4, 5, 2, 6
    encoder = ContextEncoder(
        obs_dim=obs_dim, act_dim=act_dim, hidden_dim=32, depth=2, num_heads=4,
        context_length=context_length,
    ).eval()
    dynamics = MeanFlowDynamicsAdapter(
        obs_dim=obs_dim, act_dim=act_dim, hidden_dim=32, depth=2, num_heads=4
    ).eval()
    policy = GaussianPolicy(obs_dim=obs_dim, hidden_dim=32, act_dim=act_dim)
    normalization = Normalization()

    # A seed window near the start of an episode: only one past action is real.
    states = torch.randn(batch_size, context_length, obs_dim)
    states[:, :2] = 0.0
    actions = torch.zeros(batch_size, context_length, act_dim)
    actions[:, 2] = torch.rand(batch_size, act_dim)
    action_mask = torch.zeros(batch_size, context_length, dtype=torch.bool)
    action_mask[:, 2] = True

    rollout = imagine_rollout(
        context_encoder=encoder,
        dynamics_adapter=dynamics,
        gaussian_policy=policy,
        normalization=normalization,
        history_states=states,
        history_actions=actions,
        history_action_mask=action_mask,
        rollout_horizon=horizon,
    )

    proposed = rollout.proposed_actions.reshape(horizon, batch_size, act_dim)
    next_states = rollout.next_states.reshape(horizon, batch_size, obs_dim)
    imagined = rollout.next_context.pooled.reshape(horizon, batch_size, -1)
    for step in range(horizon):
        states, actions, action_mask = update_history_window(
            states, actions, action_mask, proposed[step], next_states[step]
        )
        with torch.no_grad():
            expected = encoder(
                normalization.normalize_obs(states), actions, history_action_mask=action_mask
            ).pooled
        torch.testing.assert_close(imagined[step], expected)
