from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from dipawm.rollout.baseline_fpo import BaselineFpoEpisode, BaselineFpoRolloutBatch
from dipawm.utils.optim import OptimizerLike


@dataclass(slots=True)
class BaselineFpoTrainer:
    policy: nn.Module
    value_model: nn.Module
    policy_optimizer: OptimizerLike
    value_optimizer: OptimizerLike
    fpo_clipping_epsilon: float = 0.05
    normalize_advantage: bool = True
    average_losses_before_exp: bool = True

    @torch.no_grad()
    def annotate_rollout(self, episode: BaselineFpoEpisode) -> BaselineFpoRolloutBatch:
        chunk_rewards = episode.chunk_rewards.unsqueeze(-1)
        discounts = episode.discounts.unsqueeze(-1)

        V_current = self.value_model(episode.current_states)
        V_next = self.value_model(episode.next_states)
        value_targets = chunk_rewards + discounts * V_next
        advantages = value_targets - V_current

        return BaselineFpoRolloutBatch(
            current_states=episode.current_states,
            next_states=episode.next_states,
            action_chunks=episode.action_chunks,
            chunk_rewards=chunk_rewards,
            discounts=discounts,
            flow_loss_eps=episode.flow_loss_eps,
            flow_loss_t=episode.flow_loss_t,
            initial_flow_loss=episode.initial_flow_loss,
            advantages=advantages,
            value_targets=value_targets,
        )

    def update_policy_and_value(self, batch: BaselineFpoRolloutBatch) -> dict[str, float]:
        if batch.advantages is None or batch.value_targets is None:
            raise ValueError("Batch must be annotated with advantages and value_targets.")

        # Policy FPO loss
        current_flow_loss = self.policy.compute_flow_matching_loss(
            current_state=batch.current_states,
            target_actions=batch.action_chunks,
            eps=batch.flow_loss_eps,
            t=batch.flow_loss_t,
            reduce_samples=False,
        )
        initial_flow_loss = batch.initial_flow_loss

        if self.average_losses_before_exp:
            ratio = torch.exp(
                initial_flow_loss.mean(dim=-1, keepdim=True) - current_flow_loss.mean(dim=-1, keepdim=True)
            )
        else:
            ratio = torch.exp(torch.clamp(initial_flow_loss - current_flow_loss, min=-3.0, max=3.0))

        advantages = batch.advantages
        if self.normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        surrogate1 = ratio * advantages
        surrogate2 = torch.clamp(ratio, 1 - self.fpo_clipping_epsilon, 1 + self.fpo_clipping_epsilon) * advantages
        policy_loss = -torch.min(surrogate1, surrogate2).mean()

        self.policy_optimizer.zero_grad(set_to_none=True)
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.policy_optimizer.step()

        # Value loss
        V_current = self.value_model(batch.current_states)
        value_loss = F.mse_loss(V_current, batch.value_targets.detach())

        self.value_optimizer.zero_grad(set_to_none=True)
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.value_model.parameters(), max_norm=1.0)
        self.value_optimizer.step()

        return {
            "policy_loss": policy_loss.detach().item(),
            "value_loss": value_loss.detach().item(),
            "ratio_mean": ratio.mean().detach().item(),
        }
