"""Diagnostic trainer: standard SAC on the real environment, no world model.

Standard SAC (Haarnoja et al. 2018):
  - Twin Q-networks with clipped double-Q targets
  - Tanh-squashed Gaussian actor (reparameterization gradient)
  - Automatic entropy tuning
  - One gradient step per env step (off-policy)
  - No context encoder — raw observations only
"""
from __future__ import annotations

import copy
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from dipawm.config import GaussianSACConfig
from dipawm.data.transition_buffer import TransitionReplayBuffer
from dipawm.envs import GymEnv, make_gym_env
from dipawm.models.dsrl import DsrlActor, DsrlCritic
from dipawm.utils import maybe_compile, resolve_device, seed_everything
from dipawm.utils.optim import AdamWConfig, SimpleAdamW


def run_gaussian_direct_sac(config: GaussianSACConfig, env: GymEnv | None = None) -> None:
    seed_everything(config.seed)
    device = resolve_device(config.device)

    owned_env = env is None
    if env is None:
        env = make_gym_env(config.env_id)
    obs_dim = env.spec.obs_dim
    act_dim = env.spec.act_dim

    # action_horizon=1 → noise_dim == act_dim; actions in [-1, 1]^act_dim via tanh
    actor = DsrlActor(
        feature_dim=obs_dim,
        action_horizon=1,
        act_dim=act_dim,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        action_magnitude=1.0,
    ).to(device)

    critic = DsrlCritic(
        feature_dim=obs_dim,
        noise_dim=act_dim,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
    ).to(device)
    target_critic = copy.deepcopy(critic).eval()
    for p in target_critic.parameters():
        p.requires_grad_(False)

    actor = maybe_compile(actor)
    critic = maybe_compile(critic)
    target_critic = maybe_compile(target_critic)

    target_entropy = (
        config.target_entropy if config.target_entropy is not None else -float(act_dim)
    )
    log_alpha = torch.zeros(1, requires_grad=True, device=device)

    # weight_decay=0 matches SB3 SAC (plain Adam); AdamW's default 0.01
    # shrinks Q-network weights each step, which keeps Q-values small and
    # significantly slows Bellman convergence in practice.
    actor_opt  = SimpleAdamW(list(actor.parameters()),  AdamWConfig(lr=config.actor_lr,  weight_decay=0.0))
    critic_opt = SimpleAdamW(list(critic.parameters()), AdamWConfig(lr=config.critic_lr, weight_decay=0.0))
    alpha_opt  = SimpleAdamW([log_alpha],                AdamWConfig(lr=config.alpha_lr,  weight_decay=0.0))

    # TransitionReplayBuffer stores actions in the "noise" slot
    buffer = TransitionReplayBuffer(
        capacity=config.replay_buffer_capacity,
        obs_dim=obs_dim,
        noise_dim=act_dim,
    )

    log_dir = config.output_root / config.experiment_name / f"seed{config.seed}"
    writer  = SummaryWriter(log_dir=str(log_dir))
    recent_returns: deque[float] = deque(maxlen=100)

    obs, _ = env.reset(seed=config.seed)
    ep_return = 0.0

    try:
        for step in range(config.train_steps):

            # ----------------------------------------------------------------
            # Collect one transition
            # ----------------------------------------------------------------
            if step < config.warmup_steps:
                action = np.random.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
            else:
                actor.eval()
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs, device=device).unsqueeze(0)
                    action_t, _ = actor.sample(obs_t)
                action = action_t[0].cpu().numpy()

            next_obs, reward, terminated, truncated, _ = env.step(action)
            ep_return += reward
            done = terminated or truncated

            # Only termination stops bootstrapping: truncated episodes still
            # take the next state's value.
            buffer.add(obs, action, next_obs, reward, 0.0 if terminated else config.gamma)

            if done:
                recent_returns.append(ep_return)
                ep_return = 0.0
                obs, _ = env.reset()
            else:
                obs = next_obs

            # ----------------------------------------------------------------
            # Gradient update (one step per env step, off-policy)
            # ----------------------------------------------------------------
            if step < config.warmup_steps or len(buffer) < config.batch_size:
                continue

            actor.train()
            batch = buffer.sample(config.batch_size, device=device)
            alpha = log_alpha.exp().detach()

            # Critic update
            with torch.no_grad():
                next_act, next_lp = actor.sample(batch.next_states)
                next_q  = target_critic.q_min(batch.next_states, next_act) \
                          - alpha * next_lp.unsqueeze(-1)
                target_q = batch.rewards + batch.discounts * next_q

            q1, q2 = critic(batch.states, batch.noises)
            critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
            critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            critic_opt.step()

            # Actor update
            new_act, log_prob = actor.sample(batch.states)
            q_pi = critic.q_min(batch.states, new_act)
            actor_loss = (alpha * log_prob.unsqueeze(-1) - q_pi).mean()
            actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            actor_opt.step()

            # Alpha update
            alpha_loss = (-log_alpha * (log_prob + target_entropy).detach()).mean()
            alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            alpha_opt.step()

            # Soft-update target critic
            for p, tp in zip(critic.parameters(), target_critic.parameters()):
                tp.data.mul_(1.0 - config.tau)
                tp.data.add_(config.tau * p.data)

            # ----------------------------------------------------------------
            # Logging
            # ----------------------------------------------------------------
            if step % config.log_every == 0:
                mean_ret = (
                    sum(recent_returns) / len(recent_returns)
                    if recent_returns else float("nan")
                )
                print(
                    f"step={step:7d}  "
                    f"mean(100)={mean_ret:8.2f}  "
                    f"critic={critic_loss.item():.4f}  "
                    f"actor={actor_loss.item():.4f}  "
                    f"alpha={alpha.item():.4f}  "
                    f"log_pi={log_prob.mean().item():.3f}"
                )
                writer.add_scalar("train/mean_return_100", mean_ret,              step)
                writer.add_scalar("train/critic_loss",     critic_loss.item(),    step)
                writer.add_scalar("train/actor_loss",      actor_loss.item(),     step)
                writer.add_scalar("train/alpha",           alpha.item(),          step)
                writer.add_scalar("train/log_prob",        log_prob.mean().item(), step)

    finally:
        writer.close()
        if owned_env:
            env.close()
