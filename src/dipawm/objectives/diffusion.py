from __future__ import annotations

from dataclasses import dataclass

import torch

from dipawm.data.normalization import Normalization
from dipawm.data.schemas import DiffusionPretrainBatch, PolicyCondition, Stage2RolloutBatch
from dipawm.models.context import ContextEncoder
from dipawm.models.policy import DiffusionPolicy

Tensor = torch.Tensor


@dataclass(slots=True)
class FlowMatchingLossConfig:
    path_type: str = "linear"


class DiffusionPretrainLoss:
    """Simple linear flow-matching loss for action chunks."""

    def __init__(self, config: FlowMatchingLossConfig | None = None) -> None:
        self.config = config or FlowMatchingLossConfig()

    def __call__(
        self,
        context_encoder: ContextEncoder,
        policy: DiffusionPolicy,
        batch: DiffusionPretrainBatch,
    ) -> dict[str, Tensor]:
        with torch.no_grad():
            context = context_encoder(
                batch.history_states,
                batch.history_actions,
                history_action_mask=batch.history_action_mask,
            )

        condition = PolicyCondition(context=context, current_state=batch.current_state)
        target_actions = batch.target_action_chunk
        noise = torch.randn_like(target_actions)
        t = torch.rand(target_actions.shape[0], device=target_actions.device)
        noisy_actions = self._interpolate_actions(target_actions, noise, t)
        target_velocity = noise - target_actions

        pred_velocity = policy(condition, noisy_actions=noisy_actions, t=t)
        mask = batch.action_chunk_mask.unsqueeze(-1).to(dtype=pred_velocity.dtype)
        loss = _masked_mse(pred_velocity, target_velocity, mask)
        return {"loss": loss}

    def _interpolate_actions(self, target_actions: Tensor, noise: Tensor, t: Tensor) -> Tensor:
        t_view = t.view(-1, 1, 1)
        if self.config.path_type == "linear":
            return (1.0 - t_view) * target_actions + t_view * noise
        raise ValueError(f"Unsupported flow-matching path_type: {self.config.path_type}")


def _masked_mse(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    sq = ((pred - target) ** 2) * mask
    return sq.sum() / mask.sum().clamp_min(1.0)


@dataclass(slots=True)
class FpoLossConfig:
    clipping_epsilon: float = 0.05
    normalize_advantage: bool = True
    average_losses_before_exp: bool = True


class FpoLoss:
    def __init__(self, config: FpoLossConfig | None = None, normalization: Normalization | None = None) -> None:
        self.config = config or FpoLossConfig()
        self.normalization = normalization

    def __call__(
        self,
        policy: DiffusionPolicy,
        batch: Stage2RolloutBatch,
    ) -> dict[str, Tensor]:
        if batch.advantages is None:
            raise ValueError("Stage2RolloutBatch must contain advantages for FPO updates.")
        if not hasattr(batch.action_info, "loss_eps"):
            raise ValueError("FPO requires FlowActionInfo in Stage2RolloutBatch.action_info.")

        current_state = (
            self.normalization.normalize_obs(batch.current_state)
            if self.normalization is not None
            else batch.current_state
        )
        condition = PolicyCondition(context=batch.context, current_state=current_state)
        current_flow_loss = policy.compute_flow_matching_loss(
            condition=condition,
            target_actions=batch.action_chunk,
            eps=batch.action_info.loss_eps,
            t=batch.action_info.loss_t,
            reduce_samples=False,
        )
        initial_flow_loss = batch.action_info.initial_flow_loss
        if self.config.average_losses_before_exp:
            loss_diff = initial_flow_loss.mean(dim=-1, keepdim=True) - current_flow_loss.mean(dim=-1, keepdim=True)
        else:
            loss_diff = initial_flow_loss - current_flow_loss
        ratio = torch.exp(torch.clamp(loss_diff, min=-3.0, max=3.0))

        advantages = batch.advantages
        if self.config.normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        surrogate1 = ratio * advantages
        surrogate2 = torch.clamp(ratio, 1 - self.config.clipping_epsilon, 1 + self.config.clipping_epsilon) * advantages
        policy_loss = -torch.min(surrogate1, surrogate2).mean()
        return {
            "policy_loss": policy_loss,
            "ratio_mean": ratio.mean(),
            "clipped_ratio_mean": (torch.abs(ratio - 1.0) > self.config.clipping_epsilon).float().mean(),
            "ratio_min": ratio.min(),
            "ratio_max": ratio.max(),
        }
