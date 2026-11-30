from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from dipawm.data import ImaginationBuffer, ImaginationRolloutBatch, PolicyCondition, WorldModelBatch
from dipawm.data.normalization import Normalization
from dipawm.models.value.critic import ValueModel
from dipawm.objectives import MeanFlowWorldModelLoss
from dipawm.rollout import imagine_rollout
from dipawm.utils.optim import OptimizerLike


@dataclass(slots=True)
class Stage1Trainer:
    context_encoder: nn.Module
    dynamics_adapter: nn.Module
    gaussian_policy: nn.Module
    value_model: ValueModel
    normalization: Normalization
    world_model_objective: MeanFlowWorldModelLoss | None = None
    world_model_optimizer: OptimizerLike | None = None
    policy_optimizer: OptimizerLike | None = None
    value_optimizer: OptimizerLike | None = None
    # EMA copy of dynamics_adapter used for imagination rollouts (inference only).
    # The flow loss computes dudt via finite differences on the live model — using
    # the EMA here would break the self-consistency condition since dudt = ∂u_θ/∂t
    # must belong to the same model as the velocity prediction.
    dynamics_adapter_ema: nn.Module | None = None
    wm_ema_tau: float = 0.9999
    # Slow-moving (Polyak-averaged) copy of value_model used only for the slowreg
    # regularization term below (DreamerV3 slowtar: False — bootstrap targets and
    # the advantage baseline use the live value_model, not this one).
    value_target_model: ValueModel | None = None
    value_target_tau: float = 0.02
    grad_clip_norm: float = 1.0
    flow_spike_log_threshold: float = 5.0  # rescaled for obs_dim-normalized flow_loss; see stages.py
    discount: float = 0.99
    lambda_return: float = 0.95
    entropy_coef: float = 0.01
    slowreg: float = 1.0
    last_rollout_batch_size: int = 1
    last_rollout_horizon: int = 1
    return_range_ema: float = 1.0
    return_range_ema_momentum: float = 0.99
    return_range_low_quantile: float = 0.05
    return_range_high_quantile: float = 0.95
    return_range_min_scale: float = 1.0

    def decode_value(self, condition: PolicyCondition) -> torch.Tensor:
        """Predict value in natural (unnormalized) return space using the live model."""
        with torch.no_grad():
            return self.value_model.predict(condition)

    def build_imagination_buffer(
        self,
        history_states: torch.Tensor,
        history_actions: torch.Tensor,
        history_action_mask: torch.Tensor,
        rollout_horizon: int,
        sampling_schedule: Sequence[float] = (1.0, 0.0),
        deterministic_policy: bool = False,
    ) -> ImaginationBuffer:
        # Switch to eval mode for deterministic representations and dynamics.
        # The imagination rollout only needs to collect (states, actions, rewards,
        # contexts) as seeds for the BPTT actor update — it does not need a live
        # computation graph here.  The BPTT gradient is computed in
        # update_actor_and_value by resampling a fresh action and calling the
        # dynamics adapter with grad enabled at that point.
        self.context_encoder.eval()
        self.dynamics_adapter.eval()
        buffer = ImaginationBuffer()
        self.last_rollout_batch_size = history_states.shape[0]
        self.last_rollout_horizon = rollout_horizon
        inference_adapter = self.dynamics_adapter_ema if self.dynamics_adapter_ema is not None else self.dynamics_adapter
        with torch.no_grad():
            rollout_batch = imagine_rollout(
                context_encoder=self.context_encoder,
                dynamics_adapter=inference_adapter,
                gaussian_policy=self.gaussian_policy,
                normalization=self.normalization,
                history_states=history_states,
                history_actions=history_actions,
                history_action_mask=history_action_mask,
                rollout_horizon=rollout_horizon,
                sampling_schedule=sampling_schedule,
                deterministic_policy=deterministic_policy,
            )
        buffer.add(rollout_batch)
        return buffer

    def update_world_model(self, batch: WorldModelBatch) -> dict[str, float]:
        if self.world_model_objective is None or self.world_model_optimizer is None:
            raise ValueError("Stage1Trainer requires world_model_objective and world_model_optimizer for model updates.")

        # Both the dynamics adapter and context encoder are trained on real
        # transitions.  The encoder learns to represent the current policy's
        # behaviour patterns; the adapter learns to predict their consequences.
        self.context_encoder.train()
        self.dynamics_adapter.train()
        losses = self.world_model_objective(
            context_encoder=self.context_encoder,
            dynamics_adapter=self.dynamics_adapter,
            batch=batch,
        )

        # Use the unweighted raw loss for spike detection: the weighted loss is capped
        # at ~1.0 per sample by adaptive weighting and would never exceed the threshold.
        flow_loss_raw = losses["flow_loss_raw"].item()
        is_spike = flow_loss_raw > self.flow_spike_log_threshold
        if is_spike:
            print(
                f"[FLOW_SPIKE] flow_raw={flow_loss_raw:.1f}"
                f"  dudt_max={losses['dudt_abs_max'].item():.3f}"
                f"  v_rms={losses['v_state_rms'].item():.3f}"
                f"  corr_rms={losses['correction_rms'].item():.3f}"
                f"  h_max={losses['time_diff_max'].item():.3f}"
            )

        self.world_model_optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()

        if is_spike:
            ctx_gnorm = sum(
                p.grad.norm().item() ** 2
                for p in self.context_encoder.parameters()
                if p.grad is not None
            ) ** 0.5
            dyn_gnorm = sum(
                p.grad.norm().item() ** 2
                for p in self.dynamics_adapter.parameters()
                if p.grad is not None
            ) ** 0.5
            print(f"[FLOW_SPIKE_GRAD] ctx_grad={ctx_gnorm:.1f}  dyn_grad={dyn_gnorm:.1f}  (clip_norm={self.grad_clip_norm})")

        wm_params = list(self.dynamics_adapter.parameters()) + list(self.context_encoder.parameters())
        torch.nn.utils.clip_grad_norm_(wm_params, max_norm=self.grad_clip_norm)
        self.world_model_optimizer.step()

        if self.dynamics_adapter_ema is not None:
            with torch.no_grad():
                for p_ema, p_live in zip(self.dynamics_adapter_ema.parameters(), self.dynamics_adapter.parameters()):
                    p_ema.data.lerp_(p_live.data, 1.0 - self.wm_ema_tau)

        with torch.no_grad():
            ctx_pnorm = sum(p.data.norm().item() ** 2 for p in self.context_encoder.parameters()) ** 0.5
            dyn_pnorm = sum(p.data.norm().item() ** 2 for p in self.dynamics_adapter.parameters()) ** 0.5
            dyn_sub_norms = {
                name: sum(p.data.norm().item() ** 2 for p in child.parameters()) ** 0.5
                for name, child in self.dynamics_adapter.named_children()
            }
            for comp in ("self_attn", "ada_mod", "norm2", "cross_attn", "ffn"):
                sq = sum(
                    p.data.norm().item() ** 2
                    for block in self.dynamics_adapter.blocks
                    for p in getattr(block, comp).parameters()
                )
                dyn_sub_norms[f"blocks_{comp}"] = sq ** 0.5

        result = {f"wm_{name}": value.detach().item() for name, value in losses.items()}
        result["wm_ctx_param_norm"] = ctx_pnorm
        result["wm_dyn_param_norm"] = dyn_pnorm
        for name, norm in dyn_sub_norms.items():
            result[f"wm_dyn_{name}_norm"] = norm
        return result

    def annotate_imagination_batch(self, batch: ImaginationRolloutBatch) -> ImaginationRolloutBatch:
        """Compute lambda returns for value-function training.

        compute_lambda_returns must walk the full horizon for every trajectory in
        the batch in one vectorized pass, but any step after a given trajectory's
        own termination is fictional — the world model was never trained to be
        meaningful past that point. Those rows are dropped here (STORM-style hard
        exclusion) before the batch reaches the value/policy update, since nothing
        else in the pipeline distinguishes a real terminal transition from an
        imagined post-terminal one.

        The returned ``value_targets`` are used to train the value model via MSE.
        The ``advantages`` field is no longer used by the BPTT actor update but is
        kept for backward compatibility with any diagnostic logging.
        """
        if batch.context is None or batch.next_context is None:
            raise ValueError("Imagination batch must include current and next context for actor-critic updates.")
        next_condition = PolicyCondition(context=batch.next_context, current_state=self.normalization.normalize_obs(batch.next_states))
        with torch.no_grad():
            # Bootstrap from the live value model (DreamerV3 slowtar: False default).
            # value_target_model is used only for the slowreg regularization term
            # in update_actor_and_value, not as a bootstrap or baseline source.
            next_values = self.value_model.predict(next_condition)
            target_values = self.compute_lambda_returns(
                rewards=batch.rewards,
                continuation=batch.continuation,
                next_values=next_values,
            )

        valid = self._valid_row_mask(batch.continuation)
        return ImaginationRolloutBatch(
            current_state=batch.current_state[valid],
            proposed_actions=batch.proposed_actions[valid],
            raw_proposed_actions=batch.raw_proposed_actions[valid] if batch.raw_proposed_actions is not None else None,
            rewards=batch.rewards[valid],
            next_states=batch.next_states[valid],
            continuation=batch.continuation[valid],
            context=batch.context[valid],
            next_context=batch.next_context[valid],
            log_probs=batch.log_probs[valid] if batch.log_probs is not None else None,
            entropies=batch.entropies[valid] if batch.entropies is not None else None,
            advantages=None,   # not used by BPTT actor — avoids stale normalization issues
            value_targets=target_values[valid],
        )

    def _valid_row_mask(self, continuation: torch.Tensor) -> torch.Tensor:
        """Rows whose trajectory had not yet terminated as of this step.

        A row is valid iff every earlier step (0..step-1) in its trajectory had
        continuation > 0.5. The terminal transition itself (continuation <= 0.5
        at its own step) is kept — it's the last real transition; only steps
        strictly after it are the batching artifact.
        """
        continuation_seq = self._reshape_rollout_sequence(continuation)  # [H, B, 1]
        alive_seq = (continuation_seq > 0.5).float()
        prior_alive = torch.cat([
            torch.ones_like(alive_seq[:1]),
            torch.cumprod(alive_seq[:-1], dim=0),
        ], dim=0)
        return prior_alive.reshape(-1) > 0.5

    def compute_lambda_returns(
        self,
        rewards: torch.Tensor,
        continuation: torch.Tensor,
        next_values: torch.Tensor,
    ) -> torch.Tensor:
        rewards_seq = self._reshape_rollout_sequence(rewards)
        continuation_seq = self._reshape_rollout_sequence(continuation)
        next_values_seq = self._reshape_rollout_sequence(next_values)

        horizon, batch_size, _ = rewards_seq.shape
        lambda_returns = torch.zeros_like(rewards_seq)
        bootstrap = next_values_seq[-1]
        for step in reversed(range(horizon)):
            alive = (continuation_seq[step] > 0.5).float()
            bootstrap = rewards_seq[step] + self.discount * alive * (
                (1.0 - self.lambda_return) * next_values_seq[step] + self.lambda_return * bootstrap
            )
            lambda_returns[step] = bootstrap
        return lambda_returns.reshape(horizon * batch_size, -1)

    def update_actor_and_value(self, batch: ImaginationRolloutBatch) -> dict[str, float]:
        if self.policy_optimizer is None or self.value_optimizer is None:
            raise ValueError("Stage1Trainer requires both policy_optimizer and value_optimizer for updates.")
        if batch.context is None or batch.value_targets is None:
            raise ValueError("Annotated imagination batch is required for actor and value updates.")
        if batch.raw_proposed_actions is None:
            raise ValueError("Annotated imagination batch must contain raw_proposed_actions for log_prob recomputation.")

        # -----------------------------------------------------------------------
        # Actor update — REINFORCE with normalized advantage (DreamerV3 eq. 6).
        #
        # Re-evaluate the policy at the stored imagination states so the gradient
        # flows through the current policy parameters (not the stale rollout copy).
        # The context is stop-gradiented — the actor must not update the encoder.
        #
        # Log_prob is recomputed on the raw (pre-clip) actions stored in
        # raw_proposed_actions.  Using the clipped actions here produces
        # log N(boundary; mean, std) which becomes astronomically negative when
        # the policy mean drifts outside the action bounds — see GaussianPolicy.sample().
        # -----------------------------------------------------------------------
        normalized_current_state = self.normalization.normalize_obs(batch.current_state)

        condition = PolicyCondition(context=batch.context.detach(), current_state=normalized_current_state)

        dist = self.gaussian_policy.distribution(condition)
        log_probs = dist.log_prob(batch.raw_proposed_actions).sum(dim=-1, keepdim=True)  # [B, 1]
        entropy = dist.entropy().sum(dim=-1, keepdim=True)                               # [B, 1]

        # Advantage baseline uses the live value model (DreamerV3 slowtar: False
        # default) — the same model being updated below in this step.
        value_baseline = self.decode_value(condition)
        advantage = (batch.value_targets - value_baseline).detach()

        # retnorm: EMA of the 95th-5th percentile return range (DreamerV3 eq. 7).
        r_range = (
            torch.quantile(batch.value_targets.detach(), self.return_range_high_quantile)
            - torch.quantile(batch.value_targets.detach(), self.return_range_low_quantile)
        ).item()
        self.return_range_ema = self.return_range_ema_momentum * self.return_range_ema + (1.0 - self.return_range_ema_momentum) * r_range
        S = max(self.return_range_min_scale, self.return_range_ema)
        adv_scaled = (advantage / S).detach()

        policy_loss = -(adv_scaled * log_probs).mean() - self.entropy_coef * entropy.mean()

        self.policy_optimizer.zero_grad(set_to_none=True)
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.gaussian_policy.parameters(), max_norm=self.grad_clip_norm)
        self.policy_optimizer.step()

        # -----------------------------------------------------------------------
        # Value update — two-hot CE against natural-space lambda returns + slow
        # value regularization. The slowreg term (DreamerV3, active even under
        # slowtar: False) pulls the live value toward the EMA target's
        # predictions, damping large jumps in the value head between steps.
        # Both value_model and value_target_model predict in natural return
        # space, so slow_preds is directly comparable to value_targets.
        # -----------------------------------------------------------------------
        if self.value_target_model is not None:
            slow_preds = self.value_target_model.predict(condition).detach()
            value_loss = (
                self.value_model.loss(condition, batch.value_targets)
                + self.slowreg * self.value_model.loss(condition, slow_preds)
            )
        else:
            value_loss = self.value_model.loss(condition, batch.value_targets)
        self.value_optimizer.zero_grad(set_to_none=True)
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.value_model.parameters(), max_norm=self.grad_clip_norm)
        self.value_optimizer.step()

        # Polyak-update the target network after each value gradient step.
        if self.value_target_model is not None:
            with torch.no_grad():
                for p, pt in zip(self.value_model.parameters(), self.value_target_model.parameters()):
                    pt.data.lerp_(p.data, self.value_target_tau)

        return {
            "policy_loss": policy_loss.detach().item(),
            "value_loss": value_loss.detach().item(),
            "mean_advantage": advantage.mean().detach().item(),
            "std_advantage": advantage.std().detach().item(),
            "return_range_S": S,
            "mean_lambda_return": batch.value_targets.mean().detach().item(),
            "std_lambda_return": batch.value_targets.std().detach().item(),
            "mean_value_pred": value_baseline.mean().detach().item(),
            "mean_policy_entropy": entropy.mean().detach().item(),
        }

    def _reshape_rollout_sequence(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim != 2:
            raise ValueError("Expected rollout tensor with shape [T*B, D].")
        expected = self.last_rollout_horizon * self.last_rollout_batch_size
        if tensor.shape[0] != expected:
            raise ValueError("Rollout tensor does not match the stored rollout horizon and batch size.")
        return tensor.reshape(self.last_rollout_horizon, self.last_rollout_batch_size, -1)
