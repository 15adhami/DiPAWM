"""Diagnostic trainer: standard on-policy PPO on the real environment, no world model.

Algorithm (stable-baselines3 PPO style):
  Per update iteration:
    1. Collect n_steps env steps, maintaining a rolling context window.
       Episode boundaries are tracked explicitly; context resets on env.reset().
    2. Compute GAE advantages over the full n_steps batch.
       Terminated episodes (Hopper fell): bootstrap value = 0.
       Truncated episodes (max steps reached): bootstrap value = V(s_terminal).
    3. Normalise advantages across the full n_steps batch — NOT per-episode.
    4. Run ppo_epochs x minibatch gradient updates.
       Old log-probs are fixed at collection time (stored in lp_buf).
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from dipawm.config import GaussianDirectPGConfig
from dipawm.data.history import build_history_window
from dipawm.data.schemas import ContextEncoding, PolicyCondition
from dipawm.envs import GymEnv, make_gym_env
from dipawm.models.value import ValueModel
from dipawm.utils import (
    create_adamw,
    load_stage0_checkpoint,
    load_stage0_gaussian_policy_checkpoint,
    maybe_compile,
    resolve_device,
    seed_everything,
)


def run_gaussian_direct_pg(config: GaussianDirectPGConfig, env: GymEnv | None = None) -> None:
    seed_everything(config.seed)
    device = resolve_device(config.device)

    owned_env = env is None
    if env is None:
        env = make_gym_env(config.env_id)
    obs_dim = env.spec.obs_dim
    act_dim = env.spec.act_dim

    context_encoder, _, normalization, stage0_cfg = load_stage0_checkpoint(
        checkpoint_path=config.init_world_model_checkpoint,
        obs_dim=obs_dim,
        act_dim=act_dim,
    )
    context_encoder = context_encoder.to(device).eval()
    for p in context_encoder.parameters():
        p.requires_grad_(False)
    context_encoder = maybe_compile(context_encoder)
    normalization = normalization.to(device)
    ctx_len    = stage0_cfg.context_length
    hidden_dim = stage0_cfg.hidden_dim

    gaussian_policy, value_model, _ = load_stage0_gaussian_policy_checkpoint(
        checkpoint_path=config.init_gaussian_policy_checkpoint,
        obs_dim=obs_dim,
        hidden_dim=hidden_dim,
        act_dim=act_dim,
    )
    if value_model is None:
        raise ValueError(
            "Direct PG needs a pretrained value model, but the warmstart checkpoint was made with value_train_steps=0."
        )
    gaussian_policy = gaussian_policy.to(device)
    value_model     = value_model.to(device)
    gaussian_policy.set_action_bounds(
        torch.from_numpy(env.spec.action_low).to(device),
        torch.from_numpy(env.spec.action_high).to(device),
    )
    gaussian_policy = maybe_compile(gaussian_policy)
    value_model     = maybe_compile(value_model)
    # Keep the BC value model as the initialisation.
    # With V≈307 for expert states: delta_t = r_t + γ·V(s_{t+1}) - V(s_t) ≈ +0.63
    # for BC-quality steps, and strongly negative for steps where Hopper destabilises.
    # A fresh V=0 model gives advantages ≈ discounted future returns (always positive),
    # causing batch normalisation to push log_std to the clamp in the first update.

    policy_optimizer = create_adamw(gaussian_policy.parameters(), lr=config.actor_learning_rate)
    value_optimizer  = create_adamw(value_model.parameters(),     lr=config.value_learning_rate)

    n = config.n_steps
    # Rollout buffers (CPU numpy; converted to GPU tensors in the update phase)
    obs_buf  = np.zeros((n, obs_dim),    dtype=np.float32)  # normalised observation
    ctx_buf  = np.zeros((n, hidden_dim), dtype=np.float32)  # context.pooled
    act_buf  = np.zeros((n, act_dim),    dtype=np.float32)  # raw (unclipped) sample, which lp_buf scores
    lp_buf   = np.zeros(n,              dtype=np.float32)   # log_prob at collection time
    val_buf  = np.zeros(n,              dtype=np.float32)   # V(s) at collection time
    rew_buf  = np.zeros(n,              dtype=np.float32)
    end_buf  = np.zeros(n,              dtype=bool)         # episode ended this step
    boot_buf = np.zeros(n,              dtype=np.float32)   # bootstrap V at episode end

    log_dir = config.output_root / config.experiment_name / f"seed{config.seed}"
    writer  = SummaryWriter(log_dir=str(log_dir))
    recent_returns: deque[float] = deque(maxlen=100)

    # -------------------------------------------------------------------------
    # Current episode so far (single env); the context window is built from it.
    # -------------------------------------------------------------------------
    ep_states: list[np.ndarray] = []
    ep_actions: list[np.ndarray] = []

    def reset_hist(initial_obs: np.ndarray) -> None:
        ep_states[:] = [initial_obs]
        ep_actions.clear()

    def push_hist(action: np.ndarray, next_obs: np.ndarray) -> None:
        """Record *action* taken and *next_obs* observed."""
        ep_actions.append(action)
        ep_states.append(next_obs)

    def encode_ctx() -> np.ndarray:
        """Return context.pooled [hidden_dim] via the frozen encoder."""
        hs, ha, hm = build_history_window(ep_states, ep_actions, ctx_len, act_dim)
        hs = hs.unsqueeze(0).to(device)
        ha = ha.unsqueeze(0).to(device)
        hm = hm.unsqueeze(0).to(device)
        with torch.no_grad():
            ctx = context_encoder(normalization.normalize_obs(hs), ha, history_action_mask=hm)
        return ctx.pooled[0].cpu().numpy()

    def make_cond_single(obs_norm: np.ndarray, ctx_pooled: np.ndarray) -> PolicyCondition:
        """Build a single-sample PolicyCondition for collection-time inference."""
        return PolicyCondition(
            context=ContextEncoding(
                tokens=torch.zeros(1, ctx_len, hidden_dim, device=device),
                pooled=torch.as_tensor(ctx_pooled, device=device).unsqueeze(0),
            ),
            current_state=torch.as_tensor(obs_norm, device=device).unsqueeze(0),
        )

    raw_obs, _ = env.reset(seed=config.seed)
    reset_hist(raw_obs)
    ep_return = 0.0

    try:
        for update in range(config.train_steps):

            # =================================================================
            # Phase 1 — Collect n_steps env steps
            # =================================================================
            gaussian_policy.eval()
            value_model.eval()

            for step in range(n):
                ctx_np    = encode_ctx()
                obs_norm  = normalization.normalize_obs(
                    torch.as_tensor(raw_obs, device=device).unsqueeze(0)
                )[0].cpu().numpy()

                obs_buf[step] = obs_norm
                ctx_buf[step] = ctx_np

                cond = make_cond_single(obs_norm, ctx_np)
                with torch.no_grad():
                    action_t, raw_action_t, lp_t, _ = gaussian_policy.sample(cond)
                    val_t             = value_model.predict(cond)

                action_np     = action_t[0].cpu().numpy()  # within env limits: executed and kept in history
                act_buf[step] = raw_action_t[0].cpu().numpy()
                lp_buf[step]  = lp_t[0, 0].item()
                val_buf[step] = val_t[0, 0].item()

                next_raw, reward, terminated, truncated, _ = env.step(action_np)
                rew_buf[step] = reward
                ep_return    += reward
                done          = terminated or truncated
                end_buf[step] = done

                if done:
                    if truncated:
                        # Hopper survived to max steps: bootstrap V at the actual
                        # terminal observation (before the env reset).
                        push_hist(action_np, next_raw)
                        term_ctx  = encode_ctx()
                        term_norm = normalization.normalize_obs(
                            torch.as_tensor(next_raw, device=device).unsqueeze(0)
                        )[0].cpu().numpy()
                        with torch.no_grad():
                            boot_buf[step] = value_model.predict(
                                make_cond_single(term_norm, term_ctx)
                            )[0, 0].item()
                    else:
                        boot_buf[step] = 0.0  # true terminal: Hopper fell

                    recent_returns.append(ep_return)
                    ep_return  = 0.0
                    next_raw, _ = env.reset()
                    reset_hist(next_raw)
                else:
                    push_hist(action_np, next_raw)

                raw_obs = next_raw

            # Bootstrap value for the last step if the episode is still running
            if not end_buf[-1]:
                last_ctx  = encode_ctx()
                last_norm = normalization.normalize_obs(
                    torch.as_tensor(raw_obs, device=device).unsqueeze(0)
                )[0].cpu().numpy()
                with torch.no_grad():
                    last_value = value_model.predict(
                        make_cond_single(last_norm, last_ctx)
                    )[0, 0].item()
            else:
                last_value = 0.0  # boot_buf[-1] already set; unused

            # =================================================================
            # Phase 2 — GAE over the full n_steps batch
            #
            # At episode boundaries (end_buf[t] = True):
            #   next_val = boot_buf[t]  (0 if terminated, V(s_T) if truncated)
            #   carry    = 0            (stop GAE from bleeding into the new episode)
            # Otherwise:
            #   next_val = val_buf[t+1] (or last_value for the very last step)
            #   carry    = 1
            # =================================================================
            adv_buf  = np.zeros(n, dtype=np.float32)
            last_gae = 0.0
            for t in reversed(range(n)):
                if end_buf[t]:
                    next_val = boot_buf[t]
                    carry    = 0.0
                elif t == n - 1:
                    next_val = last_value
                    carry    = 1.0
                else:
                    next_val = val_buf[t + 1]
                    carry    = 1.0
                delta    = rew_buf[t] + config.discount * next_val - val_buf[t]
                last_gae = delta + config.discount * config.gae_lambda * carry * last_gae
                adv_buf[t] = last_gae

            val_tgt_buf = adv_buf + val_buf

            # Normalise advantages across the FULL batch (not per-episode)
            adv_norm = (adv_buf - adv_buf.mean()) / (adv_buf.std() + 1e-8)

            # =================================================================
            # Phase 3 — PPO epochs
            # =================================================================
            obs_dev = torch.as_tensor(obs_buf,     device=device)
            ctx_dev = torch.as_tensor(ctx_buf,     device=device)
            act_dev = torch.as_tensor(act_buf,     device=device)
            lp_old  = torch.as_tensor(lp_buf,      device=device)
            adv_dev = torch.as_tensor(adv_norm,    device=device)
            vt_dev  = torch.as_tensor(val_tgt_buf, device=device)

            gaussian_policy.train()
            value_model.train()

            sum_ploss = sum_vloss = sum_ent = sum_clip = sum_ratio = 0.0
            n_mb = 0

            for _epoch in range(config.ppo_epochs):
                perm = torch.randperm(n, device=device)
                for mb_start in range(0, n, config.minibatch_size):
                    mb = perm[mb_start : mb_start + config.minibatch_size]
                    mb_cond = PolicyCondition(
                        context=ContextEncoding(
                            tokens=torch.zeros(len(mb), ctx_len, hidden_dim, device=device),
                            pooled=ctx_dev[mb],
                        ),
                        current_state=obs_dev[mb],
                    )

                    dist    = gaussian_policy.distribution(mb_cond)
                    new_lp  = dist.log_prob(act_dev[mb]).sum(dim=-1)
                    entropy = dist.entropy().sum(dim=-1)

                    log_ratio = (new_lp - lp_old[mb]).clamp(-10.0, 10.0)
                    ratio = log_ratio.exp()
                    surr1 = ratio * adv_dev[mb]
                    surr2 = torch.clamp(ratio,
                                        1.0 - config.ppo_clip_eps,
                                        1.0 + config.ppo_clip_eps) * adv_dev[mb]
                    policy_loss = (-torch.min(surr1, surr2).mean()
                                   - config.entropy_coef * entropy.mean())

                    value_loss = value_model.loss(mb_cond, vt_dev[mb].unsqueeze(-1))

                    policy_optimizer.zero_grad(set_to_none=True)
                    policy_loss.backward()
                    pg_norm = nn.utils.clip_grad_norm_(gaussian_policy.parameters(), 0.5)
                    if torch.isfinite(pg_norm):
                        policy_optimizer.step()
                    else:
                        policy_optimizer.zero_grad(set_to_none=True)

                    value_optimizer.zero_grad(set_to_none=True)
                    value_loss.backward()
                    vg_norm = nn.utils.clip_grad_norm_(value_model.parameters(), 0.5)
                    if torch.isfinite(vg_norm):
                        value_optimizer.step()
                    else:
                        value_optimizer.zero_grad(set_to_none=True)

                    sum_ploss += policy_loss.detach().item()
                    sum_vloss += value_loss.detach().item()
                    sum_ent   += entropy.mean().detach().item()
                    sum_clip  += ((ratio - 1.0).abs() > config.ppo_clip_eps).float().mean().detach().item()
                    sum_ratio += ratio.mean().detach().item()
                    n_mb      += 1

            # =================================================================
            # Logging
            # =================================================================
            mean_return = (sum(recent_returns) / len(recent_returns)
                           if recent_returns else float("nan"))

            if (update + 1) % config.log_every == 0 or update == 0:
                total_steps = (update + 1) * n
                d           = max(n_mb, 1)
                print(
                    f"update={update+1:4d}  "
                    f"steps={total_steps:8d}  "
                    f"mean(100)={mean_return:8.2f}  "
                    f"ploss={sum_ploss/d:+.4f}  "
                    f"vloss={sum_vloss/d:8.2f}  "
                    f"ratio={sum_ratio/d:.3f}  "
                    f"clip={sum_clip/d:.2f}  "
                    f"H={sum_ent/d:.3f}"
                )
                writer.add_scalar("train/mean_return_100", mean_return,   total_steps)
                writer.add_scalar("train/policy_loss",     sum_ploss / d, total_steps)
                writer.add_scalar("train/value_loss",      sum_vloss / d, total_steps)
                writer.add_scalar("train/entropy",         sum_ent   / d, total_steps)
                writer.add_scalar("train/clip_frac",       sum_clip  / d, total_steps)
                writer.add_scalar("train/ratio",           sum_ratio / d, total_steps)

    finally:
        writer.close()
        if owned_env:
            env.close()
