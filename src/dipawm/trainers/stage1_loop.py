from __future__ import annotations

import copy
from collections import deque
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from dipawm.config import Stage1Config
from dipawm.data import (
    EpisodeReplayBuffer,
    Normalization,
    PolicyCondition,
    build_history_window,
    replay_window_to_world_model_batch,
    state_mask_from_action_mask,
)
from dipawm.envs import GymEnv, make_gym_env
from dipawm.eval import wm_open_loop_diagnostics
from dipawm.objectives import MeanFlowLossConfig, MeanFlowWorldModelLoss
from dipawm.rollout import collect_gaussian_policy_episode, sample_meanflow_transitions, update_history_window
from dipawm.rollout.collector import EpisodeAccumulator
from dipawm.utils import CheckpointManifest, CompositeOptimizer, create_adamw, load_torch_artifact, maybe_compile, resolve_device, seed_everything, utc_timestamp

from .stage1 import Stage1Trainer
from .stage1_init import initialize_stage1_components


def run_stage1(config: Stage1Config, env: GymEnv | None = None) -> None:
    seed_everything(config.seed)
    device = resolve_device(config.device)

    owned_env = False
    if env is None:
        env = make_gym_env(config.env_id)
        owned_env = True

    obs_dim = env.spec.obs_dim
    act_dim = env.spec.act_dim
    scratch_normalization = None
    if config.init_world_model_checkpoint is None:
        scratch_normalization = Normalization()
        print("[stage1] No Stage 0 checkpoint — initializing world model from scratch.")
    init = initialize_stage1_components(config, obs_dim=obs_dim, act_dim=act_dim, normalization=scratch_normalization)

    wm_replay = EpisodeReplayBuffer(
        context_length=config.context_length,
        prediction_horizon=config.prediction_horizon,
        capacity=config.replay_buffer_capacity,
    )

    context_encoder = init.context_encoder.to(device)
    context_encoder.eval()
    dynamics_adapter = init.dynamics_adapter.to(device)
    gaussian_policy = init.gaussian_policy.to(device)
    value_model = init.value_model.to(device)
    value_target_model = copy.deepcopy(value_model)
    value_target_model.eval()
    for p in value_target_model.parameters():
        p.requires_grad_(False)
    normalization = init.normalization.to(device)

    start_step = 0
    env_steps = 0
    resume_data: dict | None = None
    if config.resume_from_checkpoint is not None:
        resume_data = load_torch_artifact(config.resume_from_checkpoint)
        start_step = resume_data["step"]
        if start_step >= config.train_steps:
            raise ValueError(
                f"{config.resume_from_checkpoint} has already completed {start_step} training steps, so there is "
                f"nothing left to run with train_steps={config.train_steps}. Set a larger train_steps (--train-steps)."
            )
        context_encoder.load_state_dict(resume_data["context_encoder"])
        dynamics_adapter.load_state_dict(resume_data["dynamics_adapter"])
        gaussian_policy.load_state_dict(resume_data["gaussian_policy"])
        value_model.load_state_dict(resume_data["value_model"])
        value_target_model.load_state_dict(resume_data["value_target_model"])
        env_steps = resume_data["env_steps"]
        resume_replay_path = Path(config.resume_from_checkpoint).with_stem(
            Path(config.resume_from_checkpoint).stem + "_replay"
        )
        wm_replay.load_state_dict(load_torch_artifact(resume_replay_path))
        print(f"Resumed replay buffer ({wm_replay.num_transitions} transitions) from {resume_replay_path}")
        print(f"Resumed from step {start_step} ({env_steps} env steps)")

    dynamics_adapter_ema = copy.deepcopy(dynamics_adapter)
    dynamics_adapter_ema.eval()
    for p in dynamics_adapter_ema.parameters():
        p.requires_grad_(False)
    if resume_data is not None:
        dynamics_adapter_ema.load_state_dict(resume_data["dynamics_adapter_ema"])

    context_encoder = maybe_compile(context_encoder)
    dynamics_adapter = maybe_compile(dynamics_adapter)
    dynamics_adapter_ema = maybe_compile(dynamics_adapter_ema)
    gaussian_policy = maybe_compile(gaussian_policy)
    value_model = maybe_compile(value_model)
    value_target_model = maybe_compile(value_target_model)

    trainer = Stage1Trainer(
        context_encoder=context_encoder,
        dynamics_adapter=dynamics_adapter,
        dynamics_adapter_ema=dynamics_adapter_ema,
        wm_ema_tau=config.stage1_wm_ema_tau,
        gaussian_policy=gaussian_policy,
        value_model=value_model,
        normalization=normalization,
        world_model_objective=MeanFlowWorldModelLoss(MeanFlowLossConfig(
            path_type=config.flow_path_type,
            weighting=config.flow_weighting,
            time_sampler=config.flow_time_sampler,
            time_mu=config.flow_time_mu,
            time_sigma=config.flow_time_sigma,
            ratio_r_not_equal_t=config.flow_ratio_r_not_equal_t,
            adaptive_p=config.flow_adaptive_p,
            flow_loss_weight=config.flow_loss_weight,
            reward_loss_weight=config.reward_loss_weight,
            continuation_loss_weight=config.continuation_loss_weight,
            reward_num_bins=config.reward_num_bins,
            reward_label_smoothing=config.reward_label_smoothing,
            dudt_method=config.flow_dudt_method,
        )),
        world_model_optimizer=CompositeOptimizer([
            create_adamw(dynamics_adapter.parameters(), lr=config.world_model_learning_rate, beta1=config.adam_beta1, beta2=config.adam_beta2, weight_decay=config.adam_weight_decay, eps=config.adam_eps),
            create_adamw(context_encoder.parameters(), lr=config.world_model_learning_rate * config.context_encoder_lr_scale, beta1=config.adam_beta1, beta2=config.adam_beta2, weight_decay=config.adam_weight_decay, eps=config.adam_eps),
        ]),
        policy_optimizer=create_adamw(gaussian_policy.parameters(), lr=config.actor_learning_rate, beta1=config.adam_beta1, beta2=config.adam_beta2, weight_decay=config.adam_weight_decay, eps=config.adam_eps),
        value_optimizer=create_adamw(value_model.parameters(), lr=config.value_learning_rate, beta1=config.adam_beta1, beta2=config.adam_beta2, weight_decay=config.adam_weight_decay, eps=config.adam_eps),
        value_target_model=value_target_model,
        value_target_tau=config.value_target_tau,
        slowreg=config.slowreg,
        grad_clip_norm=config.grad_clip_norm,
        flow_spike_log_threshold=config.flow_spike_log_threshold,
        discount=config.discount,
        lambda_return=config.lambda_return,
        entropy_coef=config.entropy_coef,
        return_range_ema_momentum=config.return_range_ema_momentum,
        return_range_low_quantile=config.return_range_low_quantile,
        return_range_high_quantile=config.return_range_high_quantile,
        return_range_min_scale=config.return_range_min_scale,
    )
    if resume_data is not None:
        trainer.world_model_optimizer.load_state_dict(resume_data["world_model_optimizer"])
        trainer.policy_optimizer.load_state_dict(resume_data["policy_optimizer"])
        trainer.value_optimizer.load_state_dict(resume_data["value_optimizer"])
        trainer.return_range_ema = resume_data["return_range_ema"]

    action_low_t =torch.from_numpy(env.spec.action_low).to(device)
    action_high_t = torch.from_numpy(env.spec.action_high).to(device)
    gaussian_policy.set_action_bounds(action_low_t, action_high_t)

    log_dir = config.output_root / config.experiment_name / f"seed{config.seed}"
    writer = SummaryWriter(log_dir=str(log_dir))
    final_metrics: dict[str, float] = {}
    recent_returns: deque[float] = deque(maxlen=config.recent_returns_window)
    latest_episode_return: float | None = None

    # Checkpoints are only written after warmup, so a resumed run goes straight to training.
    run_warmup = resume_data is None
    if not run_warmup:
        print("[warmup] Skipped: resuming from a checkpoint.")

    # --- Warmup: fill replay buffer with enough experience before training ---
    if run_warmup and env is not None and config.warmup_transitions > 0:
        print(f"[warmup] Collecting until {config.warmup_transitions} transitions in replay buffer...")
        total_transitions = 0
        warmup_ep = 0
        while total_transitions < config.warmup_transitions:
            collected = collect_gaussian_policy_episode(
                env=env,
                context_encoder=context_encoder,
                gaussian_policy=gaussian_policy,
                normalization=normalization,
                context_length=config.context_length,
                device=device,
                seed=config.seed + 1_000_000 + warmup_ep,
                deterministic=config.deterministic_collection,
            )
            wm_replay.add_episode(
                states=collected.states,
                actions=collected.actions,
                rewards=collected.rewards,
                dones=collected.dones,
            )
            total_transitions += int(collected.actions.shape[0])
            warmup_ep += 1
        print(f"[warmup] Done: {len(wm_replay)} episodes / {total_transitions} transitions in replay buffer.")

    # --- Warmup: WM-only pre-training on collected transitions ---
    if run_warmup and config.warmup_wm_steps > 0:
        print(f"[warmup] Pre-training WM for {config.warmup_wm_steps} steps on warmup transitions...")
        for _ in range(config.warmup_wm_steps):
            real_window = wm_replay.sample_window(batch_size=config.batch_size)
            real_window = move_dataclass_tensors_to_device(real_window, device)
            wm_batch = replay_window_to_world_model_batch(real_window, normalization=normalization)
            trainer.update_world_model(wm_batch)
        print(f"[warmup] WM pre-training done.")

    # --- Per-step collection state ---
    # Reset env fresh after warmup so the main loop starts from a clean episode.
    ep_count = 0
    if env is not None:
        obs_col, _ = env.reset(seed=config.seed + 2_000_000)
        acc_col = EpisodeAccumulator(states=[obs_col], actions=[], rewards=[], dones=[])
    else:
        obs_col = None
        acc_col = None

    # Saved as "step" in every checkpoint. The final save also runs when a run is interrupted
    # partway through an iteration, so only finished iterations are counted.
    completed_steps = start_step

    try:
        for step in range(start_step, config.train_steps):
            iter_start_env_steps = env_steps

            # ================================================================
            # COLLECTION: env_steps_per_train_step env steps interleaved with
            # training so the replay buffer grows continuously during learning.
            # ================================================================
            if env is not None:
                for _ in range(config.env_steps_per_train_step):
                    # Sample action from the current policy
                    with torch.no_grad():
                        context_encoder.eval()
                        window_states, window_actions, window_mask = build_history_window(
                            states=acc_col.states,
                            actions=acc_col.actions,
                            context_length=config.context_length,
                            act_dim=act_dim,
                        )
                        hist_s_t = torch.as_tensor(window_states, dtype=torch.float32, device=device).unsqueeze(0)
                        hist_a_t = torch.as_tensor(window_actions, dtype=torch.float32, device=device).unsqueeze(0)
                        hist_m_t = torch.as_tensor(window_mask, dtype=torch.bool, device=device).unsqueeze(0)
                        ctx = context_encoder(
                            normalization.normalize_obs(hist_s_t),
                            hist_a_t,
                            history_action_mask=hist_m_t,
                        )
                        cur_s_t = torch.as_tensor(obs_col, dtype=torch.float32, device=device).unsqueeze(0)
                        cond = PolicyCondition(
                            context=ctx,
                            current_state=normalization.normalize_obs(cur_s_t),
                        )
                        action_t, _, _, _ = gaussian_policy.sample(cond, deterministic=config.deterministic_collection)
                        action_np = np.clip(
                            action_t.squeeze(0).cpu().numpy(),
                            env.spec.action_low,
                            env.spec.action_high,
                        ).astype(np.float32)

                    next_obs, reward, terminated, truncated, _ = env.step(action_np)
                    done = terminated or truncated
                    env_steps += 1

                    acc_col.actions.append(action_np)
                    acc_col.rewards.append(float(reward))
                    acc_col.dones.append(float(terminated))  # truncation ≠ termination: cont=1 for time-limit cutoffs
                    acc_col.states.append(next_obs)
                    obs_col = next_obs

                    if done:
                        episode = acc_col.to_episode()
                        latest_episode_return = float(episode.rewards.sum())
                        recent_returns.append(latest_episode_return)

                        T_r = episode.rewards.shape[0]

                        # --- V calibration + WM diagnostics (every N episodes) ---
                        if ep_count % config.diag_every_n_episodes == 0:
                            with torch.no_grad():
                                context_encoder.eval()
                                t_eval = int(torch.randint(0, T_r, (1,)).item())
                                disc_gt = sum(
                                    config.discount ** (t - t_eval) * float(episode.rewards[t])
                                    for t in range(t_eval, T_r)
                                )
                                hist_s, hist_a, hist_mask = build_history_window(
                                    states=episode.states[:t_eval + 1],
                                    actions=episode.actions[:t_eval],
                                    context_length=config.context_length,
                                    act_dim=act_dim,
                                )
                                hist_len = int(state_mask_from_action_mask(hist_mask).sum())
                                ctx_diag = context_encoder(
                                    normalization.normalize_obs(hist_s.unsqueeze(0).to(device)),
                                    hist_a.unsqueeze(0).to(device),
                                    history_action_mask=hist_mask.unsqueeze(0).to(device),
                                )
                                s_eval = episode.states[t_eval:t_eval + 1].to(device)
                                cond_diag = PolicyCondition(
                                    context=ctx_diag,
                                    current_state=normalization.normalize_obs(s_eval),
                                )
                                v_real = float(trainer.decode_value(cond_diag).mean())

                                act_real = episode.actions[t_eval:t_eval + 1].to(device)
                                future_actions_wm = torch.zeros(1, config.prediction_horizon, act_dim, device=device)
                                future_actions_wm[0, 0] = act_real[0]
                                future_action_mask_wm = torch.zeros(1, config.prediction_horizon, dtype=torch.bool, device=device)
                                future_action_mask_wm[0, 0] = True
                                transition_wm, cont_logits = sample_meanflow_transitions(
                                    dynamics_adapter=dynamics_adapter_ema,
                                    context=ctx_diag,
                                    future_actions=future_actions_wm,
                                    future_action_mask=future_action_mask_wm,
                                    schedule=config.imagination_sampling_schedule,
                                )
                                wm_r_pred = float(transition_wm[0, 0, -1:])
                                r_actual = float(episode.rewards[t_eval])
                                wm_cont_prob = float(torch.sigmoid(cont_logits[0, 0]))

                                t_term = T_r - 1
                                hist_s_term, hist_a_term, hist_mask_term = build_history_window(
                                    states=episode.states[:t_term + 1],
                                    actions=episode.actions[:t_term],
                                    context_length=config.context_length,
                                    act_dim=act_dim,
                                )
                                ctx_t = context_encoder(
                                    normalization.normalize_obs(hist_s_term.unsqueeze(0).to(device)),
                                    hist_a_term.unsqueeze(0).to(device),
                                    history_action_mask=hist_mask_term.unsqueeze(0).to(device),
                                )
                                act_term = episode.actions[t_term:t_term + 1].to(device)
                                fut_a_t   = torch.zeros(1, config.prediction_horizon, act_dim, device=device)
                                fut_m_t   = torch.zeros(1, config.prediction_horizon, dtype=torch.bool, device=device)
                                fut_a_t[0, 0] = act_term[0]
                                fut_m_t[0, 0] = True
                                transition_wm_t, cont_logits_t = sample_meanflow_transitions(
                                    dynamics_adapter=dynamics_adapter_ema,
                                    context=ctx_t,
                                    future_actions=fut_a_t,
                                    future_action_mask=fut_m_t,
                                    schedule=config.imagination_sampling_schedule,
                                )
                                wm_cont_terminal = float(torch.sigmoid(cont_logits_t[0, 0]))
                                wm_r_term = float(transition_wm_t[0, 0, -1:])

                                # Sampled-action comparison: same state/context, new policy action.
                                s_term = episode.states[t_term:t_term + 1].to(device)
                                cond_term = PolicyCondition(
                                    context=ctx_t,
                                    current_state=normalization.normalize_obs(s_term),
                                )
                                sampled_act_t, _, _, _ = gaussian_policy.sample(cond_term, deterministic=False)
                                fut_a_sampled = torch.zeros(1, config.prediction_horizon, act_dim, device=device)
                                fut_m_sampled = torch.zeros(1, config.prediction_horizon, dtype=torch.bool, device=device)
                                fut_a_sampled[0, 0] = sampled_act_t[0]
                                fut_m_sampled[0, 0] = True
                                _, cont_logits_sampled = sample_meanflow_transitions(
                                    dynamics_adapter=dynamics_adapter_ema,
                                    context=ctx_t,
                                    future_actions=fut_a_sampled,
                                    future_action_mask=fut_m_sampled,
                                    schedule=config.imagination_sampling_schedule,
                                )
                                wm_cont_sampled = float(torch.sigmoid(cont_logits_sampled[0, 0]))
                                v_term = float(trainer.decode_value(cond_term).mean())
                                disc_gt_term = float(episode.rewards[t_term])
                                r_actual_term = float(episode.rewards[t_term])

                            wm_diag = wm_open_loop_diagnostics(
                                context_encoder=context_encoder,
                                dynamics_adapter=dynamics_adapter_ema,
                                normalization=normalization,
                                episode=episode,
                                t_eval=t_eval,
                                horizon=config.imagination_horizon,
                                discount=config.discount,
                                sampling_schedule=config.imagination_sampling_schedule,
                                prediction_horizon=config.prediction_horizon,
                                context_length=config.context_length,
                                act_dim=act_dim,
                                device=device,
                            )

                            print(f"[V_diag] V(s{t_eval})={v_real:.1f}  disc_G{t_eval}={disc_gt:.1f}  wm_r={wm_r_pred:.2f}  r_act={r_actual:.2f}  wm_cont={wm_cont_prob:.3f}  ep_return={latest_episode_return:.1f}  ctx={hist_len}steps")
                            if wm_diag is not None:
                                reward_mae_mean = sum(wm_diag.reward_mae_by_step) / wm_diag.K
                                state_mse_mean = sum(wm_diag.state_mse_by_step) / wm_diag.K
                                return_gap = wm_diag.wm_return_k_step - wm_diag.real_return_k_step
                                print(
                                    f"[WM_acc] K={wm_diag.K}: "
                                    f"wm_G={wm_diag.wm_return_k_step:.1f}  real_G={wm_diag.real_return_k_step:.1f}  gap={return_gap:+.2f}  "
                                    f"reward_mae={reward_mae_mean:.3f}  reward_bias={wm_diag.reward_bias:+.3f}/step  "
                                    f"cont_acc={wm_diag.continuation_accuracy:.3f}  "
                                    f"state_mse={wm_diag.state_mse_by_step[0]:.4f}->{wm_diag.state_mse_by_step[-1]:.4f}(mean={state_mse_mean:.4f})"
                                )
                                writer.add_scalar("wm_eval/state_mse_first_step", wm_diag.state_mse_by_step[0], env_steps)
                                writer.add_scalar("wm_eval/state_mse_last_step", wm_diag.state_mse_by_step[-1], env_steps)
                                writer.add_scalar("wm_eval/state_mse_mean", state_mse_mean, env_steps)
                                writer.add_scalar("wm_eval/reward_mae_mean", reward_mae_mean, env_steps)
                                writer.add_scalar("wm_eval/reward_bias", wm_diag.reward_bias, env_steps)
                                writer.add_scalar("wm_eval/continuation_accuracy", wm_diag.continuation_accuracy, env_steps)
                                writer.add_scalar("wm_eval/wm_return_k_step", wm_diag.wm_return_k_step, env_steps)
                                writer.add_scalar("wm_eval/real_return_k_step", wm_diag.real_return_k_step, env_steps)
                                writer.add_scalar("wm_eval/return_gap", return_gap, env_steps)
                            cont_target = 0.0 if terminated else 1.0
                            print(f"[WM_term] s{t_term}/ep_len={T_r}: real_act_cont={wm_cont_terminal:.3f}  sampled_act_cont={wm_cont_sampled:.3f}  (target={cont_target:.1f})")
                            print(f"[V_diag_term] V(s{t_term})={v_term:.1f}  disc_G{t_term}={disc_gt_term:.2f}  wm_r={wm_r_term:.2f}  r_act={r_actual_term:.2f}  ep_return={latest_episode_return:.1f}")
                            wm_diag_term = wm_open_loop_diagnostics(
                                context_encoder=context_encoder,
                                dynamics_adapter=dynamics_adapter_ema,
                                normalization=normalization,
                                episode=episode,
                                t_eval=t_term,
                                horizon=config.imagination_horizon,
                                discount=config.discount,
                                sampling_schedule=config.imagination_sampling_schedule,
                                prediction_horizon=config.prediction_horizon,
                                context_length=config.context_length,
                                act_dim=act_dim,
                                device=device,
                            )
                            if wm_diag_term is not None:
                                reward_mae_mean_term = sum(wm_diag_term.reward_mae_by_step) / wm_diag_term.K
                                state_mse_mean_term = sum(wm_diag_term.state_mse_by_step) / wm_diag_term.K
                                return_gap_term = wm_diag_term.wm_return_k_step - wm_diag_term.real_return_k_step
                                print(
                                    f"[WM_acc_term] K={wm_diag_term.K}: "
                                    f"wm_G={wm_diag_term.wm_return_k_step:.1f}  real_G={wm_diag_term.real_return_k_step:.1f}  gap={return_gap_term:+.2f}  "
                                    f"reward_mae={reward_mae_mean_term:.3f}  reward_bias={wm_diag_term.reward_bias:+.3f}/step  "
                                    f"cont_acc={wm_diag_term.continuation_accuracy:.3f}  "
                                    f"state_mse={wm_diag_term.state_mse_by_step[0]:.4f}->{wm_diag_term.state_mse_by_step[-1]:.4f}(mean={state_mse_mean_term:.4f})"
                                )
                                writer.add_scalar("wm_eval/term_state_mse_mean", state_mse_mean_term, env_steps)
                                writer.add_scalar("wm_eval/term_reward_mae_mean", reward_mae_mean_term, env_steps)
                                writer.add_scalar("wm_eval/term_reward_bias", wm_diag_term.reward_bias, env_steps)
                                writer.add_scalar("wm_eval/term_continuation_accuracy", wm_diag_term.continuation_accuracy, env_steps)
                                writer.add_scalar("wm_eval/term_return_gap", return_gap_term, env_steps)

                        wm_replay.add_episode(
                            states=episode.states,
                            actions=episode.actions,
                            rewards=episode.rewards,
                            dones=episode.dones,
                        )

                        # Reset for next episode
                        ep_count += 1
                        obs_col, _ = env.reset(seed=config.seed + 2_000_000 + ep_count)
                        acc_col = EpisodeAccumulator(states=[obs_col], actions=[], rewards=[], dones=[])

            # ================================================================
            # TRAINING: world model + actor-critic update
            # ================================================================
            for wm_i in range(config.wm_updates_per_step):
                real_window = wm_replay.sample_window(batch_size=config.batch_size)
                real_window = move_dataclass_tensors_to_device(real_window, device)
                wm_batch = replay_window_to_world_model_batch(real_window, normalization=normalization)
                wm_metrics = trainer.update_world_model(wm_batch)

            _cont_mask = wm_batch.future_target_mask.float()
            _cont_targets = wm_batch.target_continuation[..., 0]
            _n_valid = _cont_mask.sum().clamp(min=1.0)
            frac_terminal = float(((1.0 - _cont_targets) * _cont_mask).sum() / _n_valid)

            imagination_seed_window = wm_replay.sample_window(batch_size=config.imagination_batch_size)
            history_states = imagination_seed_window.history_states.to(device)
            history_actions = imagination_seed_window.history_actions.to(device)
            history_action_mask = imagination_seed_window.history_action_mask.to(device)
            imagination_buffer = trainer.build_imagination_buffer(
                history_states=history_states,
                history_actions=history_actions,
                history_action_mask=history_action_mask,
                rollout_horizon=config.imagination_horizon,
                sampling_schedule=config.imagination_sampling_schedule,
            )
            annotated = trainer.annotate_imagination_batch(imagination_buffer.as_batch())
            imag_cont_mean = float(annotated.continuation.mean())
            ac_metrics = trainer.update_actor_and_value(annotated)
            mean_return = sum(recent_returns) / len(recent_returns) if recent_returns else float("nan")
            final_metrics = {**wm_metrics, **ac_metrics, "mean_episode_return": mean_return, "frac_terminal": frac_terminal, "imag_cont_mean": imag_cont_mean}

            # Env-step-milestone crossing, not `env_steps % log_every == 0`: with
            # env_steps_per_train_step > 1 a single iteration can jump past an exact
            # multiple of log_every without landing on it (mirrors stage2_fpo_loop.py).
            if env_steps // config.log_every > iter_start_env_steps // config.log_every or step == start_step:
                last_str = f"{latest_episode_return:.2f}" if latest_episode_return is not None else "n/a"
                mean_str = f"{mean_return:.2f}" if recent_returns else "n/a"
                print(
                    f"step={step + 1} "
                    f"env_steps={env_steps} "
                    f"wm_ep={len(wm_replay)} "
                    f"ep_return={last_str} "
                    f"mean_return({config.recent_returns_window})={mean_str} "
                    f"wm_loss={wm_metrics['wm_loss']:.4f} "
                    f"flow_loss={wm_metrics['wm_flow_loss']:.4f} "
                    f"dudt_max={wm_metrics['wm_dudt_abs_max']:.3f} "
                    f"rew_loss={wm_metrics['wm_reward_loss']:.4f} "
                    f"rew_pred={wm_metrics['wm_mean_pred_reward']:.3f} "
                    f"rew_target={wm_metrics['wm_mean_target_reward']:.3f} "
                    f"cont_loss={wm_metrics['wm_continuation_loss']:.4f} "
                    f"term_recall={wm_metrics['wm_terminal_recall']:.2f} "
                    f"fp_rate={wm_metrics['wm_false_term_rate']:.3f} "
                    f"cont_logit={wm_metrics['wm_mean_cont_logit']:.2f} "
                    f"term_frac={frac_terminal:.4f} "
                    f"imag_cont={imag_cont_mean:.4f} "
                    f"policy_loss={ac_metrics['policy_loss']:.4f} "
                    f"adv={ac_metrics['mean_advantage']:.2f}±{ac_metrics['std_advantage']:.3f} "
                    f"S={ac_metrics['return_range_S']:.2f} "
                    f"value_loss={ac_metrics['value_loss']:.2f} "
                    f"V_pred={ac_metrics['mean_value_pred']:.1f} "
                    f"G_lambda={ac_metrics['mean_lambda_return']:.1f}±{ac_metrics['std_lambda_return']:.1f} "
                    f"H={ac_metrics['mean_policy_entropy']:.3f} "
                    f"ctx_pnorm={wm_metrics['wm_ctx_param_norm']:.1f} "
                    f"dyn_pnorm={wm_metrics['wm_dyn_param_norm']:.1f} "
                    f"dyn_blocks={wm_metrics.get('wm_dyn_blocks_norm', 0.0):.1f} "
                    f"dyn_state_h={wm_metrics.get('wm_dyn_state_head_norm', 0.0):.3f} "
                    f"dyn_rew_h={wm_metrics.get('wm_dyn_reward_head_norm', 0.0):.3f} "
                    f"dyn_cont_h={wm_metrics.get('wm_dyn_continuation_head_norm', 0.0):.3f}"
                )
                writer.add_scalar("train/wm_ctx_param_norm", wm_metrics["wm_ctx_param_norm"], env_steps)
                writer.add_scalar("train/wm_dyn_param_norm", wm_metrics["wm_dyn_param_norm"], env_steps)
                for key, val in wm_metrics.items():
                    if key.startswith("wm_dyn_") and key.endswith("_norm"):
                        writer.add_scalar(f"train/{key}", val, env_steps)
                writer.add_scalar("train/wm_loss", wm_metrics["wm_loss"], env_steps)
                writer.add_scalar("train/wm_flow_loss", wm_metrics["wm_flow_loss"], env_steps)
                writer.add_scalar("train/wm_dudt_abs_max", wm_metrics["wm_dudt_abs_max"], env_steps)
                writer.add_scalar("train/wm_reward_loss", wm_metrics["wm_reward_loss"], env_steps)
                writer.add_scalar("train/wm_mean_pred_reward", wm_metrics["wm_mean_pred_reward"], env_steps)
                writer.add_scalar("train/wm_mean_target_reward", wm_metrics["wm_mean_target_reward"], env_steps)
                writer.add_scalar("train/wm_reward_mae", wm_metrics["wm_reward_mae"], env_steps)
                writer.add_scalar("train/wm_continuation_loss", wm_metrics["wm_continuation_loss"], env_steps)
                writer.add_scalar("train/wm_false_term_rate", wm_metrics["wm_false_term_rate"], env_steps)
                writer.add_scalar("train/wm_mean_cont_logit", wm_metrics["wm_mean_cont_logit"], env_steps)
                writer.add_scalar("train/frac_terminal", frac_terminal, env_steps)
                writer.add_scalar("train/imag_cont_mean", imag_cont_mean, env_steps)
                writer.add_scalar("train/policy_loss", ac_metrics["policy_loss"], env_steps)
                writer.add_scalar("train/mean_advantage", ac_metrics["mean_advantage"], env_steps)
                writer.add_scalar("train/return_range_S", ac_metrics["return_range_S"], env_steps)
                writer.add_scalar("train/value_loss", ac_metrics["value_loss"], env_steps)
                writer.add_scalar("train/mean_value_pred", ac_metrics["mean_value_pred"], env_steps)
                writer.add_scalar("train/mean_lambda_return", ac_metrics["mean_lambda_return"], env_steps)
                writer.add_scalar("train/std_lambda_return", ac_metrics["std_lambda_return"], env_steps)
                writer.add_scalar("train/policy_entropy", ac_metrics["mean_policy_entropy"], env_steps)
                writer.add_scalar("train/wm_replay_episodes", len(wm_replay), env_steps)
                if latest_episode_return is not None:
                    writer.add_scalar("train/episode_return", latest_episode_return, env_steps)
                if recent_returns:
                    writer.add_scalar("train/mean_episode_return_100", mean_return, env_steps)

            completed_steps = step + 1
            if config.checkpoint_every > 0 and env_steps // config.checkpoint_every > iter_start_env_steps // config.checkpoint_every:
                _save_mid_checkpoint(config, trainer, normalization, completed_steps, env_steps, wm_replay=wm_replay)

    finally:
        writer.close()
        save_stage1_artifacts(
            config=config,
            trainer=trainer,
            normalization=normalization,
            metrics=final_metrics,
            step=completed_steps,
            wm_replay=wm_replay,
            env_steps=env_steps,
        )
        if owned_env and env is not None:
            env.close()


def _save_mid_checkpoint(
    config: Stage1Config,
    trainer: Stage1Trainer,
    normalization,
    step: int,
    env_steps: int,
    wm_replay: EpisodeReplayBuffer | None = None,
) -> None:
    dataset_tag = config.dataset_id or config.env_id
    ckpt_dir = config.artifact_root / "checkpoints" / "stage1" / dataset_tag / "mid"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    base_stage0_name = Path(config.init_world_model_checkpoint).stem if config.init_world_model_checkpoint else "unknown"
    path = ckpt_dir / f"wm_from-stage0={base_stage0_name}_seed{config.seed}_step{step}.pt"
    torch.save(_checkpoint_payload(config, trainer, normalization, step, env_steps), path)
    if wm_replay is not None:
        replay_path = path.with_stem(path.stem + "_replay")
        torch.save(wm_replay.state_dict(), replay_path)
    print(f"[checkpoint] saved step {step} -> {path}")


def _checkpoint_payload(
    config: Stage1Config,
    trainer: Stage1Trainer,
    normalization,
    step: int,
    env_steps: int,
) -> dict:
    """Everything a resumed run restores; shared by mid-run and final checkpoints."""
    payload: dict = {
        "context_encoder": trainer.context_encoder.state_dict(),
        "dynamics_adapter": trainer.dynamics_adapter.state_dict(),
        "gaussian_policy": trainer.gaussian_policy.state_dict(),
        "value_model": trainer.value_model.state_dict(),
        "normalization": normalization.state_dict(),
        "step": step,
        "env_steps": env_steps,
        "config": config,
        "return_range_ema": trainer.return_range_ema,
    }
    if trainer.dynamics_adapter_ema is not None:
        payload["dynamics_adapter_ema"] = trainer.dynamics_adapter_ema.state_dict()
    if trainer.value_target_model is not None:
        payload["value_target_model"] = trainer.value_target_model.state_dict()
    if trainer.world_model_optimizer is not None:
        payload["world_model_optimizer"] = trainer.world_model_optimizer.state_dict()
    if trainer.policy_optimizer is not None:
        payload["policy_optimizer"] = trainer.policy_optimizer.state_dict()
    if trainer.value_optimizer is not None:
        payload["value_optimizer"] = trainer.value_optimizer.state_dict()
    return payload


def move_dataclass_tensors_to_device(instance, device: torch.device):
    values = {}
    for field in fields(instance):
        value = getattr(instance, field.name)
        values[field.name] = value.to(device) if isinstance(value, torch.Tensor) else value
    return type(instance)(**values)


def save_stage1_artifacts(
    config: Stage1Config,
    trainer: Stage1Trainer,
    normalization,
    metrics: dict[str, float],
    step: int,
    wm_replay: EpisodeReplayBuffer | None = None,
    env_steps: int = 0,
) -> None:
    dataset_tag = config.dataset_id or config.env_id
    artifact_dir = config.artifact_root / "checkpoints" / "stage1" / dataset_tag
    artifact_dir.mkdir(parents=True, exist_ok=True)

    base_stage0_name = Path(config.init_world_model_checkpoint).stem if config.init_world_model_checkpoint else "unknown"
    artifact_id = f"wm_from-stage0={base_stage0_name}_seed{config.seed}"
    checkpoint_path = artifact_dir / f"{artifact_id}.pt"
    manifest_path = artifact_dir / f"{artifact_id}.json"

    final_payload = _checkpoint_payload(config, trainer, normalization, step, env_steps)
    final_payload["metrics"] = metrics
    torch.save(final_payload, checkpoint_path)
    if wm_replay is not None:
        replay_path = checkpoint_path.with_stem(checkpoint_path.stem + "_replay")
        torch.save(wm_replay.state_dict(), replay_path)
        print(f"Saved Stage 1 replay buffer ({wm_replay.num_transitions} transitions) -> {replay_path}")

    manifest = CheckpointManifest(
        stage="stage1",
        artifact_type="world_model",
        artifact_id=artifact_id,
        seed=config.seed,
        created_at=utc_timestamp(),
        env_id=config.env_id,
        dataset_id=config.dataset_id,
        model_family="meanflow",
        policy_family="gaussian_actor_critic",
        context_length=config.context_length,
        prediction_horizon=config.prediction_horizon,
        hidden_dim=config.hidden_dim,
        upstream_checkpoint_ids=[base_stage0_name],
        metrics_summary=metrics,
        config_path=str(config.init_world_model_checkpoint) if config.init_world_model_checkpoint is not None else None,
    )
    manifest.to_json(manifest_path)
    print(f"Saved Stage 1 checkpoint to {checkpoint_path}")
    print(f"Saved Stage 1 manifest to {manifest_path}")
