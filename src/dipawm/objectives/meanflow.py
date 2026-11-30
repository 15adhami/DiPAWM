from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from dipawm.data.schemas import ContextEncoding, WorldModelBatch
from dipawm.models.context import ContextEncoder
from dipawm.models.dynamics import MeanFlowDynamicsAdapter
from dipawm.symlog import symlog as _symlog, SymLogTwoHotLoss as _SymLogTwoHotLoss

Tensor = torch.Tensor


@dataclass(slots=True)
class MeanFlowLossConfig:
    path_type: str = "linear"
    weighting: str = "uniform"
    time_sampler: str = "logit_normal"
    time_mu: float = -0.4
    time_sigma: float = 1.0
    ratio_r_not_equal_t: float = 0.75
    fd_eps: float = 1e-4
    dudt_method: str = "fd"  # "fd" or "jvp"
    adaptive_p: float = 1.0
    # Top-level loss weights — one per term in the total loss sum.
    flow_loss_weight: float = 1.0
    reward_loss_weight: float = 1.0
    continuation_loss_weight: float = 1.0
    # Reward head: 1 = scalar symlog-MSE; > 1 = symlog two-hot distributional (bins in [-20, 20])
    reward_num_bins: int = 255
    # Class-balance weight for the continuation head: w * mean_terminal_BCE + (1-w) * mean_non_terminal_BCE.
    # 0.5 = equal weight to both groups regardless of class frequency (~5% terminals in practice).
    # 0.0 = ignore terminals entirely; 1.0 = ignore non-terminals entirely.
    continuation_balance_weight: float = 0.5
    # Symmetric label smoothing for the continuation head: continue→1-ε, terminal→ε.
    # Caps logits at ±logit(1-ε) in both directions, preventing saturation whether the
    # agent rarely terminates (offline data) or gets stuck failing constantly (online).
    # ε=0.01 → equilibrium logits ≈ ±4.6. Training signal reduction: ~1%.
    continuation_label_smoothing: float = 0.01
    # Label smoothing for the two-hot reward distribution: blends the two-hot target
    # with a uniform distribution over all bins. Prevents the model from driving reward
    # logits arbitrarily large (same unbounded-logit issue as BCE without smoothing).
    # ε=0.01 → the model cannot improve beyond -log((1-ε+ε/255)^2) per step.
    reward_label_smoothing: float = 0.0


class MeanFlowWorldModelLoss:
    """State-space MeanFlow loss for the dynamics adapter plus supervised heads."""

    def __init__(self, config: MeanFlowLossConfig | None = None) -> None:
        self.config = config or MeanFlowLossConfig()
        self._two_hot = _SymLogTwoHotLoss(self.config.reward_num_bins, label_smoothing=self.config.reward_label_smoothing) if self.config.reward_num_bins > 1 else None

    def __call__(
        self,
        context_encoder: ContextEncoder,
        dynamics_adapter: MeanFlowDynamicsAdapter,
        batch: WorldModelBatch,
        dynamics_adapter_ema: MeanFlowDynamicsAdapter | None = None,
    ) -> dict[str, Tensor]:
        context = context_encoder(
            batch.history_states,
            batch.history_actions,
            history_action_mask=batch.history_action_mask,
        )
        return self._losses_from_context(
            context=context,
            dynamics_adapter=dynamics_adapter,
            batch=batch,
            dynamics_adapter_ema=dynamics_adapter_ema,
        )

    def _losses_from_context(
        self,
        context: ContextEncoding,
        dynamics_adapter: MeanFlowDynamicsAdapter,
        batch: WorldModelBatch,
        dynamics_adapter_ema: MeanFlowDynamicsAdapter | None = None,
    ) -> dict[str, Tensor]:
        batch_size = batch.target_state_deltas.shape[0]
        device = batch.target_state_deltas.device

        r, t = self.sample_time_steps(batch_size=batch_size, device=device)
        state_noise = torch.randn_like(batch.target_state_deltas)

        alpha_t, sigma_t, d_alpha_t, d_sigma_t = self.interpolant(t.view(-1, 1, 1))
        noisy_states = alpha_t * batch.target_state_deltas + sigma_t * state_noise
        v_state = d_alpha_t * batch.target_state_deltas + d_sigma_t * state_noise
        time_diff = (t - r).view(-1, 1, 1)

        prediction = dynamics_adapter(
            context=context,
            noisy_future_states=noisy_states,
            future_actions=batch.future_actions,
            r=r,
            t=t,
            future_action_mask=batch.future_action_mask,
        )

        # Compute dudt = du/dt along the flow trajectory, in the direction (v_state, 1)
        # for inputs (noisy_states, t) with r fixed.
        # When dynamics_adapter_ema is provided it is used as a target network for dudt,
        # giving a stable training signal even when the live model takes a bad step
        # (analogous to DQN target networks).  Without EMA the live model is used, which
        # satisfies the MeanFlow self-consistency condition exactly but is more susceptible
        # to positive-feedback instability in online RL.
        _dudt_adapter = dynamics_adapter_ema if dynamics_adapter_ema is not None else dynamics_adapter
        if self.config.dudt_method == "jvp":
            # Exact forward-mode AD.  Forces math-mode attention (no flash support for
            # forward-mode AD), so this is 6-7× slower than FD but has no truncation error.
            with torch.no_grad(), torch.autograd.forward_ad.dual_level(), \
                 torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
                noisy_states_dual = torch.autograd.forward_ad.make_dual(noisy_states.detach(), v_state.detach())
                t_dual = torch.autograd.forward_ad.make_dual(t.detach(), torch.ones_like(t))
                _jvp_pred = _dudt_adapter(
                    context=context,
                    noisy_future_states=noisy_states_dual,
                    future_actions=batch.future_actions,
                    r=r,
                    t=t_dual,
                    future_action_mask=batch.future_action_mask,
                )
                _, dudt = torch.autograd.forward_ad.unpack_dual(_jvp_pred.pred_state_deltas)
            if dudt is None:
                dudt = torch.zeros_like(noisy_states)
            dudt = dudt.detach()
        else:
            # FD approximation in the direction (v_state, 1): two flash-compatible forward
            # passes, ~3× cheaper than JVP, but O(eps) truncation error.
            # When using the live model as _dudt_adapter, reuse the main prediction output
            # as the FD base to avoid a redundant forward pass.  When using EMA, a separate
            # base pass is required since prediction came from the live model.
            _fd_eps = self.config.fd_eps
            with torch.no_grad():
                if dynamics_adapter_ema is not None:
                    _fd_base = _dudt_adapter(
                        context=context,
                        noisy_future_states=noisy_states,
                        future_actions=batch.future_actions,
                        r=r,
                        t=t,
                        future_action_mask=batch.future_action_mask,
                    ).pred_state_deltas
                else:
                    _fd_base = prediction.pred_state_deltas.detach()
                _fd_plus = _dudt_adapter(
                    context=context,
                    noisy_future_states=noisy_states + _fd_eps * v_state,
                    future_actions=batch.future_actions,
                    r=r,
                    t=t + _fd_eps,
                    future_action_mask=batch.future_action_mask,
                ).pred_state_deltas
                dudt = (_fd_plus - _fd_base) / _fd_eps
        target_velocity = v_state - time_diff * dudt

        transition_mask = batch.future_target_mask.unsqueeze(-1).to(dtype=prediction.pred_state_deltas.dtype)
        continuation_mask = batch.future_target_mask.unsqueeze(-1).to(dtype=prediction.pred_continuation_logits.dtype)
        reward_mask = batch.future_target_mask.unsqueeze(-1).to(dtype=prediction.pred_rewards.dtype)

        state_sq_error = (prediction.pred_state_deltas - target_velocity.detach()) ** 2
        # Normalize by state dimensionality so flow_loss magnitude is O(1) regardless of
        # obs_dim, matching reward_loss/continuation_loss (both masked means). Without this,
        # flow_loss scales linearly with obs_dim and reward_loss_weight/continuation_loss_weight
        # need re-tuning per environment to stay balanced against it.
        obs_dim = state_sq_error.shape[-1]
        flow_per_sample = _masked_sum(state_sq_error, transition_mask) / obs_dim

        flow_loss_raw = flow_per_sample.mean()
        if self.config.weighting == "adaptive":
            weights = 1.0 / (flow_per_sample.detach() + 1e-3).pow(self.config.adaptive_p)
            flow_loss = (weights * flow_per_sample).mean()
        else:
            flow_loss = flow_loss_raw

        if self._two_hot is not None and prediction.pred_reward_logits is not None:
            reward_loss = _masked_mean(
                self._two_hot(prediction.pred_reward_logits, batch.target_rewards),
                reward_mask,
            )
        else:
            reward_loss = _masked_mean(
                (_symlog(prediction.pred_rewards) - _symlog(batch.target_rewards)) ** 2,
                reward_mask,
            )

        eps = self.config.continuation_label_smoothing
        smoothed_continuation = batch.target_continuation * (1.0 - 2 * eps) + eps
        bce_per_step = F.binary_cross_entropy_with_logits(
            prediction.pred_continuation_logits,
            smoothed_continuation,
            reduction="none",
        )

        # Class-balanced BCE: give terminal and non-terminal groups equal weight.
        # Without balancing ~95% "continue" frames dominate and the head collapses
        # to predicting "always continue."
        valid_flat = batch.future_target_mask                                    # [B, K]
        bce_flat   = bce_per_step[..., 0]                                       # [B, K]
        is_terminal_2d = (batch.target_continuation[..., 0] < 0.5) & valid_flat
        is_continue_2d = (batch.target_continuation[..., 0] >= 0.5) & valid_flat
        n_term = is_terminal_2d.float().sum().clamp_min(1.0)
        n_cont = is_continue_2d.float().sum().clamp_min(1.0)
        w = self.config.continuation_balance_weight
        continuation_loss = (
            w * (bce_flat * is_terminal_2d.float()).sum() / n_term
            + (1.0 - w) * (bce_flat * is_continue_2d.float()).sum() / n_cont
        )

        total_loss = (self.config.flow_loss_weight * flow_loss
                      + self.config.reward_loss_weight * reward_loss
                      + self.config.continuation_loss_weight * continuation_loss)

        with torch.no_grad():
            # Finite-difference health diagnostics.
            # dudt_abs_max: largest single element; if this is large the FD approximation
            # is producing extreme correction signals.
            # correction_rms vs v_state_rms: if correction >> v_state the dudt term is
            # dominating target_velocity and likely driving the loss spike.
            # time_diff_max: if h ≈ 1 and dudt is large the product explodes.
            dudt_abs_max = dudt.abs().max()
            v_state_rms = v_state.norm(dim=-1).mean()
            correction_rms = (time_diff * dudt).norm(dim=-1).mean()
            time_diff_max = time_diff.abs().max()

            pred_logits_flat = prediction.pred_continuation_logits[..., 0]
            pred_terminal = pred_logits_flat < 0  # model says "terminal"

            n_terminal = is_terminal_2d.sum().item()
            n_continue = is_continue_2d.sum().item()

            # true positives: actual terminal, predicted terminal
            terminal_recall = (pred_terminal & is_terminal_2d).sum().item() / max(n_terminal, 1) if n_terminal > 0 else float("nan")
            # false positives: actual continue, predicted terminal
            false_term_rate = (pred_terminal & is_continue_2d).sum().item() / max(n_continue, 1) if n_continue > 0 else float("nan")
            mean_cont_logit = pred_logits_flat[valid_flat].mean().item() if valid_flat.any() else float("nan")

            # Reward prediction bias: compare predicted mean to target mean.
            mean_pred_reward = _masked_mean(prediction.pred_rewards, reward_mask).item()
            mean_target_reward = _masked_mean(batch.target_rewards, reward_mask).item()
            # Raw-units accuracy, unlike mean_pred_reward vs mean_target_reward above (which
            # only catches aggregate bias — positive and negative per-sample errors cancel).
            reward_mae = _masked_mean((prediction.pred_rewards - batch.target_rewards).abs(), reward_mask).item()

        return {
            "loss": total_loss,
            "flow_loss": flow_loss,
            "flow_loss_raw": flow_loss_raw,
            "reward_loss": reward_loss,
            "continuation_loss": continuation_loss,
            "n_terminal": torch.tensor(float(n_terminal)),
            "terminal_recall": torch.tensor(terminal_recall),
            "false_term_rate": torch.tensor(false_term_rate),
            "mean_cont_logit": torch.tensor(mean_cont_logit),
            "mean_pred_reward": torch.tensor(mean_pred_reward),
            "mean_target_reward": torch.tensor(mean_target_reward),
            "reward_mae": torch.tensor(reward_mae),
            "dudt_abs_max": dudt_abs_max,
            "v_state_rms": v_state_rms,
            "correction_rms": correction_rms,
            "time_diff_max": time_diff_max,
        }

    def interpolant(self, t: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if self.config.path_type == "linear":
            alpha_t = 1 - t
            sigma_t = t
            d_alpha_t = -torch.ones_like(t)
            d_sigma_t = torch.ones_like(t)
        elif self.config.path_type == "cosine":
            alpha_t = torch.cos(t * math.pi / 2)
            sigma_t = torch.sin(t * math.pi / 2)
            d_alpha_t = -(math.pi / 2) * torch.sin(t * math.pi / 2)
            d_sigma_t = (math.pi / 2) * torch.cos(t * math.pi / 2)
        else:
            raise ValueError(f"Unsupported path_type: {self.config.path_type}")
        return alpha_t, sigma_t, d_alpha_t, d_sigma_t

    def sample_time_steps(self, batch_size: int, device: torch.device) -> tuple[Tensor, Tensor]:
        if self.config.time_sampler == "uniform":
            samples = torch.rand(batch_size, 2, device=device)
        elif self.config.time_sampler == "logit_normal":
            samples = torch.randn(batch_size, 2, device=device)
            samples = torch.sigmoid(samples * self.config.time_sigma + self.config.time_mu)
        else:
            raise ValueError(f"Unsupported time_sampler: {self.config.time_sampler}")

        sorted_samples, _ = torch.sort(samples, dim=1)
        r = sorted_samples[:, 0]
        t = sorted_samples[:, 1]

        equal_probability = 1.0 - self.config.ratio_r_not_equal_t
        equal_mask = torch.rand(batch_size, device=device) < equal_probability
        r = torch.where(equal_mask, t, r)

        return r, t


def _masked_sum(values: Tensor, mask: Tensor) -> Tensor:
    batch_size = values.shape[0]
    flat_values = (values * mask).reshape(batch_size, -1)
    return flat_values.sum(dim=-1)


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    weighted = (values * mask).sum()
    normalizer = mask.sum().clamp_min(1.0)
    return weighted / normalizer


