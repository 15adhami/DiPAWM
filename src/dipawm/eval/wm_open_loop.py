from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from dipawm.data.history import build_history_window
from dipawm.data.normalization import Normalization
from dipawm.data.replay import Episode
from dipawm.models.context import ContextEncoder
from dipawm.models.dynamics import MeanFlowDynamicsAdapter
from dipawm.rollout import sample_meanflow_transitions, update_history_window

Tensor = torch.Tensor


@dataclass(slots=True)
class WmOpenLoopDiagnostics:
    t_eval: int
    K: int
    state_mse_by_step: list[float]
    reward_mae_by_step: list[float]
    reward_bias: float
    continuation_accuracy: float
    wm_return_k_step: float
    real_return_k_step: float


@torch.no_grad()
def wm_open_loop_diagnostics(
    context_encoder: ContextEncoder,
    dynamics_adapter: MeanFlowDynamicsAdapter,
    normalization: Normalization,
    episode: Episode,
    t_eval: int,
    horizon: int,
    discount: float,
    sampling_schedule: Sequence[float],
    prediction_horizon: int,
    context_length: int,
    act_dim: int,
    device: torch.device,
) -> WmOpenLoopDiagnostics | None:
    """Teacher-forced, autoregressive open-loop WM rollout from s_{t_eval}, compared
    step-by-step against the real trajectory it was drawn from.

    Replays the REAL actions taken (not policy- or noise-sampled ones) so error is
    attributable to the world model alone, not to policy-distribution mismatch. States
    are autoregressive on the model's own predictions (fed back through the context
    encoder each step), matching what Stage 1/2 imagination actually does, so the
    per-step curves show how prediction error compounds over the rollout.
    """
    T = episode.actions.shape[0]
    K = min(horizon, T - t_eval)
    if K <= 0:
        return None

    context_encoder.eval()
    dynamics_adapter.eval()

    hist_s, hist_a, hist_mask = build_history_window(
        states=episode.states[:t_eval + 1],
        actions=episode.actions[:t_eval],
        context_length=context_length,
        act_dim=act_dim,
    )
    hist_s = hist_s.unsqueeze(0).to(device)
    hist_a = hist_a.unsqueeze(0).to(device)
    hist_mask = hist_mask.unsqueeze(0).to(device)

    cur_state = episode.states[t_eval:t_eval + 1].to(device)
    ctx = context_encoder(normalization.normalize_obs(hist_s), hist_a, history_action_mask=hist_mask)

    state_mse_by_step: list[float] = []
    reward_mae_by_step: list[float] = []
    reward_bias_sum = 0.0
    cont_correct = 0
    wm_return = 0.0
    real_return = 0.0
    cum_disc_cont = 1.0

    for k in range(K):
        t_k = t_eval + k
        real_action = episode.actions[t_k:t_k + 1].to(device)
        fut_a = torch.zeros(1, prediction_horizon, act_dim, device=device)
        fut_m = torch.zeros(1, prediction_horizon, dtype=torch.bool, device=device)
        fut_a[0, 0] = real_action[0]
        fut_m[0, 0] = True

        transitions, cont_logits = sample_meanflow_transitions(
            dynamics_adapter=dynamics_adapter,
            context=ctx,
            future_actions=fut_a,
            future_action_mask=fut_m,
            schedule=sampling_schedule,
        )
        wm_reward = float(transitions[0, 0, -1:])
        wm_cont_prob = float(torch.sigmoid(cont_logits[0, 0]))
        wm_delta = normalization.denormalize_delta(transitions[0, 0, :-1].unsqueeze(0))
        wm_next = cur_state + wm_delta

        real_next = episode.states[t_k + 1:t_k + 2].to(device)
        state_mse_by_step.append(
            float(((normalization.normalize_obs(wm_next) - normalization.normalize_obs(real_next)) ** 2).mean())
        )

        real_reward = float(episode.rewards[t_k])
        reward_mae_by_step.append(abs(wm_reward - real_reward))
        reward_bias_sum += wm_reward - real_reward

        real_alive = 1.0 - float(episode.dones[t_k])
        cont_correct += int((wm_cont_prob >= 0.5) == (real_alive >= 0.5))

        wm_return += cum_disc_cont * wm_reward
        real_return += (discount ** k) * real_reward
        cum_disc_cont *= discount * wm_cont_prob

        hist_s, hist_a, hist_mask = update_history_window(
            history_states=hist_s,
            history_actions=hist_a,
            history_action_mask=hist_mask,
            action=real_action,
            next_state=wm_next,
        )
        ctx = context_encoder(normalization.normalize_obs(hist_s), hist_a, history_action_mask=hist_mask)
        cur_state = wm_next

    return WmOpenLoopDiagnostics(
        t_eval=t_eval,
        K=K,
        state_mse_by_step=state_mse_by_step,
        reward_mae_by_step=reward_mae_by_step,
        reward_bias=reward_bias_sum / K,
        continuation_accuracy=cont_correct / K,
        wm_return_k_step=wm_return,
        real_return_k_step=real_return,
    )
