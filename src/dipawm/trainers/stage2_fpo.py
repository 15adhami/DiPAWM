from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from dipawm.data.schemas import (
    DenoisingActionInfo,
    FlowActionInfo,
    PolicyCondition,
    Stage2DenseValueBatch,
    Stage2RolloutBatch,
    WorldModelBatch,
)
from dipawm.data.normalization import Normalization
from dipawm.objectives import FpoLoss, MeanFlowWorldModelLoss
from dipawm.rollout import imagine_fpo_rollout
from dipawm.utils.optim import OptimizerLike


@dataclass(slots=True)
class Stage2FpoTrainer:
    context_encoder: nn.Module
    dynamics_adapter: nn.Module
    diffusion_policy: nn.Module
    value_model: nn.Module
    normalization: Normalization
    world_model_objective: MeanFlowWorldModelLoss | None = None
    world_model_optimizer: OptimizerLike | None = None
    fpo_loss: FpoLoss | None = None
    policy_optimizer: OptimizerLike | None = None
    value_optimizer: OptimizerLike | None = None
    # Slow-moving (Polyak-averaged) copy of value_model used only for the slowreg
    # regularization term below — mirrors Stage1Trainer.value_target_model.
    value_target_model: nn.Module | None = None
    value_target_tau: float = 0.02
    slowreg: float = 1.0
    # Weight on the auxiliary dense (per-primitive-step) 1-step TD value loss,
    # computed from Stage2DenseValueBatch. Purely additive to the existing
    # macro-step-level value_loss below — does not affect the policy loss or
    # the compute_lambda_returns/advantages path.
    dense_value_loss_weight: float = 1.0
    flow_spike_log_threshold: float = 5.0  # rescaled for obs_dim-normalized flow_loss; see stages.py
    discount: float = 0.99
    chunk_span: int = 1
    action_horizon: int = 1
    lambda_return: float = 0.95
    grad_clip_norm: float = 1.0
    last_rollout_batch_size: int = 1
    last_rollout_horizon: int = 1
    # retnorm: EMA of the 95th-5th percentile return range (DreamerV3 eq. 7), mirrors
    # Stage1Trainer's fields of the same name. Replaces a per-batch z-score of advantages
    # with a persistent scale carried across rollouts, matching Dreamer's actual default
    # (retnorm on, advnorm off) instead of the ad-hoc z-scoring FpoLoss used previously.
    return_range_ema: float = 1.0
    return_range_ema_momentum: float = 0.99
    return_range_low_quantile: float = 0.05
    return_range_high_quantile: float = 0.95
    return_range_min_scale: float = 1.0
    # Context-encoder training ablation (see Stage2Config.context_encoder_lr_scale).
    # False (default) reproduces the original always-frozen behavior.
    train_context_encoder: bool = False
    # Running arc length (sum of per-step L2 distances) of context_encoder's pooled output,
    # measured on each step's own training batch before vs. after that step's optimizer
    # update. Unlike distance-from-a-fixed-reference, this can't be masked by the encoder
    # wandering away and back — a round trip still accumulates the full distance traveled,
    # which is what the diffusion policy actually had to adapt to. Only tracked when
    # train_context_encoder is True; stays 0.0 (and untouched) in the frozen ablation, where
    # it's structurally guaranteed to be zero.
    context_drift_cumulative: float = 0.0

    def freeze_context_encoder(self) -> None:
        self.context_encoder.eval()
        for param in self.context_encoder.parameters():
            param.requires_grad = False

    def update_world_model(self, batch: WorldModelBatch) -> dict[str, float]:
        if self.world_model_objective is None or self.world_model_optimizer is None:
            raise ValueError("Stage2FpoTrainer requires world-model optimizer and objective.")

        if self.train_context_encoder:
            self.context_encoder.train()
        self.dynamics_adapter.train()

        # Capture context_encoder's pooled output as it's already computed inside the
        # objective's forward pass below — no extra forward pass needed for the "before"
        # snapshot, only for "after" (the weights haven't moved yet, so there's nothing new
        # to compute there).
        captured_pooled: dict[str, torch.Tensor] = {}
        drift_hook = None
        if self.train_context_encoder:
            drift_hook = self.context_encoder.register_forward_hook(
                lambda module, inputs, output: captured_pooled.update(pooled=output.pooled.detach().clone())
            )
        losses = self.world_model_objective(
            context_encoder=self.context_encoder,
            dynamics_adapter=self.dynamics_adapter,
            batch=batch,
        )
        if drift_hook is not None:
            drift_hook.remove()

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
            dyn_gnorm = sum(
                p.grad.norm().item() ** 2
                for p in self.dynamics_adapter.parameters()
                if p.grad is not None
            ) ** 0.5
            print(f"[FLOW_SPIKE_GRAD] dyn_grad={dyn_gnorm:.1f}  (clip_norm={self.grad_clip_norm})")

        wm_params = list(self.dynamics_adapter.parameters())
        if self.train_context_encoder:
            wm_params += list(self.context_encoder.parameters())
        torch.nn.utils.clip_grad_norm_(wm_params, max_norm=self.grad_clip_norm)
        self.world_model_optimizer.step()

        metrics = {f"wm_{name}": value.detach().item() for name, value in losses.items()}
        if self.train_context_encoder:
            with torch.no_grad():
                context_after = self.context_encoder(
                    batch.history_states,
                    batch.history_actions,
                    history_action_mask=batch.history_action_mask,
                )
                step_dist = (
                    (context_after.pooled - captured_pooled["pooled"]).pow(2).sum(-1).sqrt().mean().item()
                )
                pooled_norm = context_after.pooled.norm(dim=-1).mean().item()
            self.context_drift_cumulative += step_dist
            metrics["wm_context_step_drift"] = step_dist
            metrics["wm_context_drift_cumulative"] = self.context_drift_cumulative
            metrics["wm_context_pooled_norm"] = pooled_norm
            metrics["wm_context_drift_ratio"] = step_dist / pooled_norm
        return metrics

    def build_stage2_rollout(
        self,
        history_states: torch.Tensor,
        history_actions: torch.Tensor,
        history_action_mask: torch.Tensor,
        macro_steps: int,
        chunk_size: int,
        fpo_samples: int,
        sampling_schedule: Sequence[float] = (1.0, 0.25, 0.0),
        num_policy_flow_steps: int = 8,
    ) -> tuple[Stage2RolloutBatch, Stage2DenseValueBatch]:
        # Switch to eval mode for deterministic representations and dynamics, mirroring
        # Stage1Trainer.build_imagination_buffer. This matters once train_context_encoder
        # is True: without it, imagination would run through a dropout-active encoder
        # left in .train() mode by update_world_model, unlike Stage 1's imagination.
        self.context_encoder.eval()
        self.dynamics_adapter.eval()
        self.last_rollout_batch_size = history_states.shape[0]
        self.last_rollout_horizon = macro_steps
        return imagine_fpo_rollout(
            context_encoder=self.context_encoder,
            dynamics_adapter=self.dynamics_adapter,
            diffusion_policy=self.diffusion_policy,
            normalization=self.normalization,
            history_states=history_states,
            history_actions=history_actions,
            history_action_mask=history_action_mask,
            macro_steps=macro_steps,
            chunk_size=chunk_size,
            fpo_samples=fpo_samples,
            sampling_schedule=sampling_schedule,
            num_policy_flow_steps=num_policy_flow_steps,
            discount=self.discount,
        )

    def annotate_rollout(self, batch: Stage2RolloutBatch) -> Stage2RolloutBatch:
        current_condition = PolicyCondition(context=batch.context, current_state=self.normalization.normalize_obs(batch.current_state))
        next_condition = PolicyCondition(context=batch.next_context, current_state=self.normalization.normalize_obs(batch.next_states))
        with torch.no_grad():
            # value_model predicts a natural-space value from its two-hot bin distribution.
            current_values = self.value_model.predict(current_condition)
            next_values = self.value_model.predict(next_condition)
            target_values = self.compute_lambda_returns(
                rewards=batch.rewards,
                continuation=batch.continuation,
                next_values=next_values,
            )
        advantages = target_values - current_values.detach()

        # retnorm: EMA of the 95th-5th percentile return range (DreamerV3 eq. 7),
        # computed once per outer step over the full rollout — mirrors
        # Stage1Trainer.update_actor_and_value's cadence rather than recomputing
        # per actor minibatch.
        r_range = (
            torch.quantile(target_values.detach(), self.return_range_high_quantile)
            - torch.quantile(target_values.detach(), self.return_range_low_quantile)
        ).item()
        self.return_range_ema = self.return_range_ema_momentum * self.return_range_ema + (1.0 - self.return_range_ema_momentum) * r_range
        scale = max(self.return_range_min_scale, self.return_range_ema)
        advantages = advantages / scale

        return Stage2RolloutBatch(
            current_state=batch.current_state,
            next_states=batch.next_states,
            action_chunk=batch.action_chunk,
            rewards=batch.rewards,
            continuation=batch.continuation,
            context=batch.context,
            next_context=batch.next_context,
            action_info=batch.action_info,
            advantages=advantages,
            value_targets=target_values,
        )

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
        bootstrap_discount = self.discount**self.chunk_span
        for step in reversed(range(horizon)):
            # Hard-threshold the aggregated chunk-continuation probability, consistent
            # with Stage1Trainer.compute_lambda_returns' alive gate — a macro-chunk
            # counted as "continuing" only if it's more likely alive than not, rather
            # than bleeding a soft probability into the bootstrap.
            alive = (continuation_seq[step] > 0.5).float()
            bootstrap = rewards_seq[step] + alive * bootstrap_discount * (
                (1.0 - self.lambda_return) * next_values_seq[step] + self.lambda_return * bootstrap
            )
            lambda_returns[step] = bootstrap
        return lambda_returns.reshape(horizon * batch_size, -1)

    def compute_dense_value_loss(self, batch: Stage2DenseValueBatch) -> torch.Tensor:
        """Auxiliary 1-step TD value-regression loss over dense per-primitive-step rows.

        Deliberately separate from compute_lambda_returns/advantages (which remain
        macro-step-level and continue to drive the FPO policy loss unchanged) — this
        only adds training signal for intermediate, sub-chunk states to the value
        function, using rows built at zero extra generation cost (see imagine_fpo_rollout).
        """
        normalized_current_state = self.normalization.normalize_obs(batch.current_state)
        normalized_next_state = self.normalization.normalize_obs(batch.next_state)
        condition = PolicyCondition(context=batch.context, current_state=normalized_current_state)
        next_condition = PolicyCondition(context=batch.context, current_state=normalized_next_state)
        with torch.no_grad():
            next_values = self.value_model.predict(next_condition)
            # Same hard-threshold alive gate as compute_lambda_returns, applied per
            # primitive step here rather than per aggregated macro-chunk.
            alive = (batch.continuation > 0.5).float()
            targets = batch.reward + alive * self.discount * next_values
        return self.value_model.loss(condition, targets)

    def update_policy_and_value(self, batch: Stage2RolloutBatch) -> dict[str, float]:
        """Single FPO policy+value gradient step on one (mini)batch.

        Called once per minibatch by run_policy_value_epochs — does not include the
        auxiliary dense value loss, which is trained separately via update_dense_value
        since it's a per-outer-step regularizer independent of the epoch/minibatch
        policy-gradient reuse below (see run_policy_value_epochs docstring).
        """
        if self.fpo_loss is None or self.policy_optimizer is None or self.value_optimizer is None:
            raise ValueError("Stage2FpoTrainer requires FPO loss and optimizers.")

        losses = self.fpo_loss(policy=self.diffusion_policy, batch=batch)
        self.policy_optimizer.zero_grad(set_to_none=True)
        losses["policy_loss"].backward()
        torch.nn.utils.clip_grad_norm_(self.diffusion_policy.parameters(), max_norm=self.grad_clip_norm)
        self.policy_optimizer.step()

        normalized_current_state = self.normalization.normalize_obs(batch.current_state)
        condition = PolicyCondition(context=batch.context, current_state=normalized_current_state)
        # value_model predicts a natural-space value; train via two-hot CE against
        # the natural-space lambda returns directly (loss() bins the targets internally).
        # The slowreg term (mirrors Stage1Trainer.update_actor_and_value) pulls the live
        # value toward the EMA target's own predictions, damping large jumps in the value
        # head between steps.
        if self.value_target_model is not None:
            slow_preds = self.value_target_model.predict(condition).detach()
            value_loss = (
                self.value_model.loss(condition, batch.value_targets.detach())
                + self.slowreg * self.value_model.loss(condition, slow_preds)
            )
        else:
            value_loss = self.value_model.loss(condition, batch.value_targets.detach())
        self.value_optimizer.zero_grad(set_to_none=True)
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.value_model.parameters(), max_norm=self.grad_clip_norm)
        self.value_optimizer.step()

        # Polyak-update the target network after each value gradient step.
        if self.value_target_model is not None:
            with torch.no_grad():
                for p, pt in zip(self.value_model.parameters(), self.value_target_model.parameters()):
                    pt.data.lerp_(p.data, self.value_target_tau)

        total_loss = losses["policy_loss"] + value_loss.detach()
        return {
            "loss": total_loss.item(),
            "policy_loss": losses["policy_loss"].detach().item(),
            "value_loss": value_loss.detach().item(),
            "ratio_mean": losses["ratio_mean"].detach().item(),
            "clipped_ratio_mean": losses["clipped_ratio_mean"].detach().item(),
            "ratio_min": losses["ratio_min"].detach().item(),
            "ratio_max": losses["ratio_max"].detach().item(),
            "return_range_S": max(self.return_range_min_scale, self.return_range_ema),
        }

    def update_dense_value(self, dense_batch: Stage2DenseValueBatch) -> dict[str, float]:
        """Auxiliary per-primitive-step value regression step, once per outer step.

        Kept outside the actor/value epoch-and-minibatch loop (run_policy_value_epochs):
        this loss has no advantages/ratio-clip machinery to justify batch reuse — it's
        plain 1-step TD regression on a buffer built once per outer step, so a single
        full-buffer gradient step here preserves the same cadence this loss always had,
        independent of how many actor epochs/minibatches now run per step.
        """
        if self.value_optimizer is None:
            raise ValueError("Stage2FpoTrainer requires a value optimizer.")
        if self.dense_value_loss_weight <= 0.0:
            return {}

        dense_value_loss = self.dense_value_loss_weight * self.compute_dense_value_loss(dense_batch)
        self.value_optimizer.zero_grad(set_to_none=True)
        dense_value_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.value_model.parameters(), max_norm=self.grad_clip_norm)
        self.value_optimizer.step()

        if self.value_target_model is not None:
            with torch.no_grad():
                for p, pt in zip(self.value_model.parameters(), self.value_target_model.parameters()):
                    pt.data.lerp_(p.data, self.value_target_tau)

        return {"dense_value_loss": dense_value_loss.detach().item()}

    def run_policy_value_epochs(
        self,
        batch: Stage2RolloutBatch,
        epochs: int,
        minibatch_size: int,
    ) -> dict[str, float]:
        """Epoch/minibatch driver over ONE annotated imagined rollout buffer.

        Mirrors external/fpo/gridworld/models/fpo.py's learn(): collect one buffer,
        then take `epochs` passes over it, each pass shuffling and slicing into
        minibatch_size-sized minibatches for a gradient step apiece. Rows are shuffled
        freely across the flattened (trajectory, chunk) dimension — annotate_rollout's
        compute_lambda_returns already resolves all sequential/temporal dependencies
        before returning flattened, self-contained per-row value_targets/advantages, so
        no trajectory-alignment constraint remains here (same as FPO's own
        GAE-then-flatten-then-shuffle pattern).
        """
        total_rows = batch.current_state.shape[0]
        step_size = min(minibatch_size, total_rows)
        metrics_sum: dict[str, float] = {}
        num_steps = 0
        for _ in range(epochs):
            perm = torch.randperm(total_rows, device=batch.current_state.device)
            for start in range(0, total_rows, step_size):
                indices = perm[start : start + step_size]
                if indices.numel() == 0:
                    continue
                minibatch = _index_stage2_rollout_batch(batch, indices)
                step_metrics = self.update_policy_and_value(minibatch)
                for key, value in step_metrics.items():
                    metrics_sum[key] = metrics_sum.get(key, 0.0) + value
                num_steps += 1
        return {key: value / num_steps for key, value in metrics_sum.items()}

    def _reshape_rollout_sequence(self, tensor: torch.Tensor) -> torch.Tensor:
        expected = self.last_rollout_batch_size * self.last_rollout_horizon
        if tensor.shape[0] != expected:
            raise ValueError("Stage 2 rollout tensor shape does not match stored rollout dimensions.")
        return tensor.reshape(self.last_rollout_horizon, self.last_rollout_batch_size, -1)


def _index_stage2_rollout_batch(batch: Stage2RolloutBatch, indices: torch.Tensor) -> Stage2RolloutBatch:
    action_info = batch.action_info
    if isinstance(action_info, FlowActionInfo):
        indexed_action_info: FlowActionInfo | DenoisingActionInfo = FlowActionInfo(
            loss_eps=action_info.loss_eps[indices],
            loss_t=action_info.loss_t[indices],
            initial_flow_loss=action_info.initial_flow_loss[indices],
        )
    elif isinstance(action_info, DenoisingActionInfo):
        indexed_action_info = DenoisingActionInfo(
            full_x_t_path=action_info.full_x_t_path[indices],
            initial_log_likelihood=action_info.initial_log_likelihood[indices],
        )
    else:
        raise TypeError(f"Unsupported Stage2RolloutBatch.action_info type: {type(action_info)!r}")

    return Stage2RolloutBatch(
        current_state=batch.current_state[indices],
        next_states=batch.next_states[indices],
        action_chunk=batch.action_chunk[indices],
        rewards=batch.rewards[indices],
        continuation=batch.continuation[indices],
        context=batch.context[indices],
        next_context=batch.next_context[indices],
        action_info=indexed_action_info,
        advantages=None if batch.advantages is None else batch.advantages[indices],
        value_targets=None if batch.value_targets is None else batch.value_targets[indices],
    )
