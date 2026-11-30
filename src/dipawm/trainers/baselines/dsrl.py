from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from dipawm.data.normalization import Normalization
from dipawm.data.transition_buffer import TransitionSample
from dipawm.models.dsrl import DsrlActor, DsrlCritic


@dataclass(slots=True)
class BaselineDsrlTrainer:
    actor: DsrlActor
    critic: DsrlCritic
    target_critic: DsrlCritic
    normalization: Normalization
    log_alpha: torch.Tensor
    actor_optimizer: Any
    critic_optimizer: Any
    alpha_optimizer: Any
    tau: float = 0.005
    target_entropy: float = -4.0

    def update(self, batch: TransitionSample) -> dict[str, float]:
        alpha = self.log_alpha.exp().detach()
        norm_states = self.normalization.normalize_obs(batch.states)
        norm_next_states = self.normalization.normalize_obs(batch.next_states)

        # Critic update
        with torch.no_grad():
            next_noise, next_log_prob = self.actor.sample(norm_next_states)
            next_q = self.target_critic.q_min(norm_next_states, next_noise) - alpha * next_log_prob.unsqueeze(-1)
            target_q = batch.rewards + batch.discounts * next_q

        q1, q2 = self.critic(norm_states, batch.noises)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()

        # Actor update
        noise, log_prob = self.actor.sample(norm_states)
        q = self.critic.q_min(norm_states, noise)
        actor_loss = (alpha * log_prob.unsqueeze(-1) - q).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_optimizer.step()

        # Alpha update
        alpha_loss = (-self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()

        self._soft_update_target()

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": alpha.item(),
            "log_prob_mean": log_prob.mean().item(),
        }

    def _soft_update_target(self) -> None:
        for p, tp in zip(self.critic.parameters(), self.target_critic.parameters()):
            tp.data.mul_(1.0 - self.tau)
            tp.data.add_(self.tau * p.data)
