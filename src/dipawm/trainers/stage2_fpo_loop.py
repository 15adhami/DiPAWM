from __future__ import annotations

import copy
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from dipawm.config import Stage2Config
from dipawm.data import (
    EpisodeReplayBuffer,
    PolicyCondition,
    build_history_window,
    load_offline_episodes,
    replay_window_to_world_model_batch,
)
from dipawm.envs import GymEnv, make_gym_env
from dipawm.eval import wm_open_loop_diagnostics
from dipawm.objectives import FpoLoss, FpoLossConfig, MeanFlowLossConfig, MeanFlowWorldModelLoss
from dipawm.rollout.collector import EpisodeAccumulator, collect_diffusion_policy_episode
from dipawm.utils import CheckpointManifest, CompositeOptimizer, create_adamw, load_torch_artifact, maybe_compile, resolve_device, seed_everything, utc_timestamp

from .stage2_fpo import Stage2FpoTrainer
from .stage2_init import initialize_stage2_components


def run_stage2_fpo(config: Stage2Config, env: GymEnv | None = None) -> None:
    if (config.stage1_replay_path is None) == (config.dataset_path is None):
        raise ValueError(
            "Stage 2 takes exactly one replay source: set either stage1_replay_path "
            "(continues Stage 1's replay buffer) or dataset_path (offline dataset)."
        )

    seed_everything(config.seed)
    device = resolve_device(config.device)

    replay = EpisodeReplayBuffer(
        context_length=config.context_length,
        prediction_horizon=config.prediction_horizon,
        capacity=config.replay_buffer_capacity,
    )
    if config.stage1_replay_path is not None:
        replay_state = load_torch_artifact(config.stage1_replay_path)
        replay.load_state_dict(replay_state)
        print(f"[stage2] Loaded Stage 1 replay buffer ({replay.num_transitions} transitions).")
        if replay.num_transitions == 0:
            raise ValueError("Stage 1 replay buffer is empty.")
        sample_ep = next(iter(replay._episodes))
        obs_dim = sample_ep.states.shape[-1]
        act_dim = sample_ep.actions.shape[-1]
    else:
        episodes = load_offline_episodes(config.dataset_path)
        if not episodes:
            raise ValueError("Stage 2 replay bootstrap dataset is empty.")
        obs_dim = episodes[0].states.shape[-1]
        act_dim = episodes[0].actions.shape[-1]
        for episode in episodes:
            replay.add_episode(
                states=episode.states,
                actions=episode.actions,
                rewards=episode.rewards,
                dones=episode.dones,
            )

    init = initialize_stage2_components(config, obs_dim=obs_dim, act_dim=act_dim)

    normalization = init.normalization.to(device)
    context_encoder = init.context_encoder.to(device)
    dynamics_adapter = init.dynamics_adapter.to(device)
    diffusion_policy = init.diffusion_policy.to(device)
    value_model = init.value_model.to(device)
    value_target_model = copy.deepcopy(value_model)
    value_target_model.eval()
    for p in value_target_model.parameters():
        p.requires_grad_(False)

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
        diffusion_policy.load_state_dict(resume_data["diffusion_policy"])
        value_model.load_state_dict(resume_data["value_model"])
        value_target_model.load_state_dict(resume_data["value_target_model"])
        env_steps = resume_data["env_steps"]
        resume_replay_path = Path(config.resume_from_checkpoint).with_stem(
            Path(config.resume_from_checkpoint).stem + "_replay"
        )
        replay.load_state_dict(load_torch_artifact(resume_replay_path))
        print(f"[stage2] Resumed replay buffer ({replay.num_transitions} transitions) from {resume_replay_path}")
        print(f"[stage2] Resumed from step {start_step} ({env_steps} env steps)")

    context_encoder = maybe_compile(context_encoder)
    dynamics_adapter = maybe_compile(dynamics_adapter)
    diffusion_policy = maybe_compile(diffusion_policy)
    value_model = maybe_compile(value_model)
    value_target_model = maybe_compile(value_target_model)

    trainer = Stage2FpoTrainer(
        context_encoder=context_encoder,
        dynamics_adapter=dynamics_adapter,
        diffusion_policy=diffusion_policy,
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
        world_model_optimizer=(
            CompositeOptimizer([
                create_adamw(dynamics_adapter.parameters(), lr=config.world_model_learning_rate, beta1=config.adam_beta1, beta2=config.adam_beta2, weight_decay=config.adam_weight_decay, eps=config.adam_eps),
                create_adamw(context_encoder.parameters(), lr=config.world_model_learning_rate * config.context_encoder_lr_scale, beta1=config.adam_beta1, beta2=config.adam_beta2, weight_decay=config.adam_weight_decay, eps=config.adam_eps),
            ])
            if config.context_encoder_lr_scale > 0.0
            else create_adamw(dynamics_adapter.parameters(), lr=config.world_model_learning_rate, beta1=config.adam_beta1, beta2=config.adam_beta2, weight_decay=config.adam_weight_decay, eps=config.adam_eps)
        ),
        # normalize_advantage=False: Stage2FpoTrainer.annotate_rollout already scales
        # advantages via a persistent EMA percentile return-range (DreamerV3 retnorm),
        # matching Stage1Trainer — a second per-batch z-score here would undo that scale.
        fpo_loss=FpoLoss(FpoLossConfig(clipping_epsilon=config.fpo_clipping_epsilon, normalize_advantage=False), normalization=normalization),
        policy_optimizer=create_adamw(diffusion_policy.parameters(), lr=config.policy_learning_rate, beta1=config.adam_beta1, beta2=config.adam_beta2, weight_decay=config.adam_weight_decay, eps=config.adam_eps),
        value_optimizer=create_adamw(value_model.parameters(), lr=config.value_learning_rate, beta1=config.adam_beta1, beta2=config.adam_beta2, weight_decay=config.adam_weight_decay, eps=config.adam_eps),
        value_target_model=value_target_model,
        value_target_tau=config.value_target_tau,
        slowreg=config.slowreg,
        return_range_ema_momentum=config.return_range_ema_momentum,
        return_range_low_quantile=config.return_range_low_quantile,
        return_range_high_quantile=config.return_range_high_quantile,
        return_range_min_scale=config.return_range_min_scale,
        dense_value_loss_weight=config.dense_value_loss_weight,
        flow_spike_log_threshold=config.flow_spike_log_threshold,
        grad_clip_norm=config.grad_clip_norm,
        discount=config.discount,
        chunk_span=config.chunk_size,
        action_horizon=config.chunk_size,
        lambda_return=config.lambda_return,
        train_context_encoder=config.context_encoder_lr_scale > 0.0,
    )
    if config.context_encoder_lr_scale <= 0.0:
        trainer.freeze_context_encoder()
    if resume_data is not None:
        trainer.world_model_optimizer.load_state_dict(resume_data["world_model_optimizer"])
        trainer.policy_optimizer.load_state_dict(resume_data["policy_optimizer"])
        trainer.value_optimizer.load_state_dict(resume_data["value_optimizer"])
        trainer.return_range_ema = resume_data["return_range_ema"]
        trainer.context_drift_cumulative = resume_data["context_drift_cumulative"]

    log_dir = config.output_root / config.experiment_name / f"seed{config.seed}"
    writer = SummaryWriter(log_dir=str(log_dir))
    final_metrics: dict[str, float] = {}
    owned_env = False
    if env is None:
        env = make_gym_env(config.env_id)
        owned_env = True

    # Checkpoints are only written after warmup, so a resumed run goes straight to training.
    run_warmup = resume_data is None
    if not run_warmup:
        print("[warmup] Skipped: resuming from a checkpoint.")

    # --- Warmup: collect online transitions with the current diffusion policy ---
    if run_warmup and config.warmup_transitions > 0:
        print(f"[warmup] Collecting until {config.warmup_transitions} new transitions in replay buffer...")
        total_transitions = 0
        warmup_ep = 0
        while total_transitions < config.warmup_transitions:
            collected = collect_diffusion_policy_episode(
                env=env,
                context_encoder=trainer.context_encoder,
                diffusion_policy=trainer.diffusion_policy,
                normalization=normalization,
                context_length=config.context_length,
                action_horizon=config.chunk_size,
                num_policy_flow_steps=config.num_policy_flow_steps,
                device=device,
                seed=config.seed + 1_000_000 + warmup_ep,
                deterministic=config.deterministic_collection,
            )
            replay.add_episode(
                states=collected.states,
                actions=collected.actions,
                rewards=collected.rewards,
                dones=collected.dones,
            )
            total_transitions += int(collected.actions.shape[0])
            warmup_ep += 1
        print(f"[warmup] Done: {len(replay)} episodes / {total_transitions} new transitions in replay buffer.")

    # --- Warmup: WM-only pre-training on the replay buffer ---
    if run_warmup and config.warmup_wm_steps > 0:
        print(f"[warmup] Pre-training WM for {config.warmup_wm_steps} steps...")
        for _ in range(config.warmup_wm_steps):
            real_window = replay.sample_window(batch_size=config.batch_size)
            real_window = move_dataclass_tensors_to_device(real_window, device)
            wm_batch = replay_window_to_world_model_batch(real_window, normalization=normalization)
            trainer.update_world_model(wm_batch)
        print("[warmup] WM pre-training done.")

    # --- Per-step collection state ---
    # Mirrors stage1_loop.py's persistent EpisodeAccumulator: online collection is
    # interleaved with training every step so the replay buffer keeps growing with
    # fresh diffusion-policy transitions, exactly like Stage 1's Gaussian-policy loop.
    ep_count = 0
    latest_episode_return: float | None = None
    obs_col, _ = env.reset(seed=config.seed + 2_000_000)
    acc_col = EpisodeAccumulator(states=[obs_col], actions=[], rewards=[], dones=[])

    # Saved as "step" in every checkpoint. The final save also runs when a run is interrupted
    # partway through an iteration, so only finished iterations are counted.
    completed_steps = start_step

    try:
        for step in range(start_step, config.train_steps):
            iter_start_env_steps = env_steps

            # ================================================================
            # COLLECTION: real_chunks_per_train_step diffusion-policy action
            # chunks interleaved with training so the replay buffer grows
            # continuously during learning (mirrors Stage 1's per-step loop).
            # ================================================================
            for _ in range(config.real_chunks_per_train_step):
                with torch.no_grad():
                    trainer.context_encoder.eval()
                    window_states, window_actions, window_mask = build_history_window(
                        states=acc_col.states,
                        actions=acc_col.actions,
                        context_length=config.context_length,
                        act_dim=act_dim,
                    )
                    hist_s_t = torch.as_tensor(window_states, dtype=torch.float32, device=device).unsqueeze(0)
                    hist_a_t = torch.as_tensor(window_actions, dtype=torch.float32, device=device).unsqueeze(0)
                    hist_m_t = torch.as_tensor(window_mask, dtype=torch.bool, device=device).unsqueeze(0)
                    ctx = trainer.context_encoder(
                        normalization.normalize_obs(hist_s_t),
                        hist_a_t,
                        history_action_mask=hist_m_t,
                    )
                    cur_s_t = torch.as_tensor(obs_col, dtype=torch.float32, device=device).unsqueeze(0)
                    cond = PolicyCondition(
                        context=ctx,
                        current_state=normalization.normalize_obs(cur_s_t),
                    )
                    action_chunk = trainer.diffusion_policy.sample_action_chunk(
                        condition=cond,
                        horizon=config.chunk_size,
                        num_steps=config.num_policy_flow_steps,
                        deterministic=config.deterministic_collection,
                    )

                done = False
                for step_action in action_chunk.squeeze(0):
                    action_np = np.clip(
                        step_action.cpu().numpy(),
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
                        break

                if done:
                    episode = acc_col.to_episode()
                    latest_episode_return = float(episode.rewards.sum())
                    replay.add_episode(
                        states=episode.states,
                        actions=episode.actions,
                        rewards=episode.rewards,
                        dones=episode.dones,
                    )

                    if ep_count % config.diag_every_n_episodes == 0:
                        T_r = episode.rewards.shape[0]
                        t_eval = int(torch.randint(0, T_r, (1,)).item())
                        trainer.context_encoder.eval()
                        trainer.dynamics_adapter.eval()
                        wm_diag = wm_open_loop_diagnostics(
                            context_encoder=trainer.context_encoder,
                            dynamics_adapter=trainer.dynamics_adapter,
                            normalization=normalization,
                            episode=episode,
                            t_eval=t_eval,
                            horizon=config.imagination_chunks * config.chunk_size,
                            discount=config.discount,
                            sampling_schedule=config.imagination_sampling_schedule,
                            prediction_horizon=config.prediction_horizon,
                            context_length=config.context_length,
                            act_dim=act_dim,
                            device=device,
                        )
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

                    ep_count += 1
                    obs_col, _ = env.reset(seed=config.seed + 2_000_000 + ep_count)
                    acc_col = EpisodeAccumulator(states=[obs_col], actions=[], rewards=[], dones=[])

            for _ in range(config.wm_updates_per_step):
                real_window = replay.sample_window(batch_size=config.batch_size)
                real_window = move_dataclass_tensors_to_device(real_window, device)
                wm_batch = replay_window_to_world_model_batch(real_window, normalization=normalization)
                wm_metrics = trainer.update_world_model(wm_batch)

            seed_window = replay.sample_window(batch_size=config.imagination_batch_size)
            history_states = seed_window.history_states.to(device)
            history_actions = seed_window.history_actions.to(device)
            history_action_mask = seed_window.history_action_mask.to(device)
            rollout, dense_value_batch = trainer.build_stage2_rollout(
                history_states=history_states,
                history_actions=history_actions,
                history_action_mask=history_action_mask,
                macro_steps=config.imagination_chunks,
                chunk_size=config.chunk_size,
                fpo_samples=config.fpo_samples,
                sampling_schedule=config.imagination_sampling_schedule,
                num_policy_flow_steps=config.num_policy_flow_steps,
            )
            annotated = trainer.annotate_rollout(rollout)
            fpo_metrics = trainer.run_policy_value_epochs(
                annotated,
                epochs=config.actor_epochs,
                minibatch_size=config.actor_minibatch_size,
            )
            dense_metrics = trainer.update_dense_value(dense_value_batch)
            final_metrics = {**wm_metrics, **fpo_metrics, **dense_metrics}

            # Env-step-milestone crossing (not `env_steps % log_every == 0`): a single
            # iteration's collection phase can advance env_steps by up to
            # real_steps_per_train_step in one jump, which could step past an exact
            # multiple of log_every without ever landing on it.
            if env_steps // config.log_every > iter_start_env_steps // config.log_every or step == start_step:
                last_str = f"{latest_episode_return:.2f}" if latest_episode_return is not None else "n/a"
                # Weight norms are only computed on log crossings (not every wm update, which
                # runs config.wm_updates_per_step times per outer iteration) to avoid paying
                # the param-iteration + item() sync cost 64x more often than it's displayed.
                with torch.no_grad():
                    ctx_pnorm = sum(p.data.norm().item() ** 2 for p in trainer.context_encoder.parameters()) ** 0.5
                    dyn_pnorm = sum(p.data.norm().item() ** 2 for p in trainer.dynamics_adapter.parameters()) ** 0.5
                    policy_pnorm = sum(p.data.norm().item() ** 2 for p in trainer.diffusion_policy.parameters()) ** 0.5
                    value_pnorm = sum(p.data.norm().item() ** 2 for p in trainer.value_model.parameters()) ** 0.5
                print(
                    f"step={step + 1} "
                    f"env_steps={env_steps} "
                    f"replay_episodes={len(replay)} "
                    f"ep_return={last_str} "
                    f"wm_loss={wm_metrics['wm_loss']:.6f} "
                    f"flow_loss={wm_metrics['wm_flow_loss']:.4f} "
                    f"rew_loss={wm_metrics['wm_reward_loss']:.4f} "
                    f"cont_loss={wm_metrics['wm_continuation_loss']:.4f} "
                    f"dudt_max={wm_metrics['wm_dudt_abs_max']:.3f} "
                    f"fpo_loss={fpo_metrics['loss']:.6f} "
                    f"ratio={fpo_metrics['ratio_mean']:.6f} "
                    f"clipped_frac={fpo_metrics['clipped_ratio_mean']:.3f} "
                    f"ratio_min={fpo_metrics['ratio_min']:.4f} "
                    f"ratio_max={fpo_metrics['ratio_max']:.4f} "
                    f"ctx_pnorm={ctx_pnorm:.1f} "
                    f"dyn_pnorm={dyn_pnorm:.1f} "
                    f"policy_pnorm={policy_pnorm:.1f} "
                    f"value_pnorm={value_pnorm:.1f}"
                )
                writer.add_scalar("train/wm_loss", wm_metrics["wm_loss"], env_steps)
                writer.add_scalar("train/wm_reward_mae", wm_metrics["wm_reward_mae"], env_steps)
                writer.add_scalar("train/wm_flow_loss", wm_metrics["wm_flow_loss"], env_steps)
                writer.add_scalar("train/wm_reward_loss", wm_metrics["wm_reward_loss"], env_steps)
                writer.add_scalar("train/wm_mean_pred_reward", wm_metrics["wm_mean_pred_reward"], env_steps)
                writer.add_scalar("train/wm_mean_target_reward", wm_metrics["wm_mean_target_reward"], env_steps)
                writer.add_scalar("train/wm_continuation_loss", wm_metrics["wm_continuation_loss"], env_steps)
                writer.add_scalar("train/wm_false_term_rate", wm_metrics["wm_false_term_rate"], env_steps)
                writer.add_scalar("train/wm_mean_cont_logit", wm_metrics["wm_mean_cont_logit"], env_steps)
                writer.add_scalar("train/wm_terminal_recall", wm_metrics["wm_terminal_recall"], env_steps)
                writer.add_scalar("train/wm_dudt_abs_max", wm_metrics["wm_dudt_abs_max"], env_steps)
                writer.add_scalar("train/wm_ctx_param_norm", ctx_pnorm, env_steps)
                writer.add_scalar("train/wm_dyn_param_norm", dyn_pnorm, env_steps)
                writer.add_scalar("train/wm_policy_param_norm", policy_pnorm, env_steps)
                writer.add_scalar("train/wm_value_param_norm", value_pnorm, env_steps)
                writer.add_scalar("train/fpo_loss", fpo_metrics["loss"], env_steps)
                writer.add_scalar("train/ratio_mean", fpo_metrics["ratio_mean"], env_steps)
                writer.add_scalar("train/clipped_ratio_mean", fpo_metrics["clipped_ratio_mean"], env_steps)
                writer.add_scalar("train/ratio_min", fpo_metrics["ratio_min"], env_steps)
                writer.add_scalar("train/ratio_max", fpo_metrics["ratio_max"], env_steps)
                writer.add_scalar("train/return_range_S", fpo_metrics["return_range_S"], env_steps)
                writer.add_scalar("train/replay_episodes", len(replay), env_steps)
                if latest_episode_return is not None:
                    writer.add_scalar("train/episode_return", latest_episode_return, env_steps)
                if "dense_value_loss" in dense_metrics:
                    writer.add_scalar("train/dense_value_loss", dense_metrics["dense_value_loss"], env_steps)
                if "wm_context_step_drift" in wm_metrics:
                    writer.add_scalar("train/context_step_drift", wm_metrics["wm_context_step_drift"], env_steps)
                    writer.add_scalar(
                        "train/context_drift_cumulative", wm_metrics["wm_context_drift_cumulative"], env_steps
                    )
                    writer.add_scalar("train/context_pooled_norm", wm_metrics["wm_context_pooled_norm"], env_steps)
                    writer.add_scalar("train/context_drift_ratio", wm_metrics["wm_context_drift_ratio"], env_steps)

            completed_steps = step + 1
            if config.checkpoint_every > 0 and env_steps // config.checkpoint_every > iter_start_env_steps // config.checkpoint_every:
                _save_mid_checkpoint(config, trainer, completed_steps, env_steps, replay=replay)
    finally:
        writer.close()
        save_stage2_fpo_artifacts(
            config=config, trainer=trainer, metrics=final_metrics, step=completed_steps, env_steps=env_steps, replay=replay
        )
        if owned_env and env is not None:
            env.close()


def _world_model_source_tag(config: Stage2Config) -> str:
    if config.stage0_world_model_checkpoint is not None:
        return f"from-stage0={Path(config.stage0_world_model_checkpoint).stem}"
    if config.stage1_world_model_checkpoint is not None:
        return f"from-stage1={Path(config.stage1_world_model_checkpoint).stem}"
    return "from-stage1=unknown"


def _save_mid_checkpoint(
    config: Stage2Config,
    trainer: Stage2FpoTrainer,
    step: int,
    env_steps: int,
    replay: EpisodeReplayBuffer | None = None,
) -> None:
    dataset_tag = config.dataset_id or config.env_id
    ckpt_dir = config.artifact_root / "checkpoints" / "stage2" / dataset_tag / "mid"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    diffusion_name = Path(config.diffusion_pretrain_checkpoint).stem if config.diffusion_pretrain_checkpoint else "from-scratch"
    path = ckpt_dir / f"wm_fpo_{_world_model_source_tag(config)}_from-pretrain={diffusion_name}_seed{config.seed}_step{step}.pt"
    torch.save(_checkpoint_payload(config, trainer, step, env_steps), path)
    if replay is not None:
        replay_path = path.with_stem(path.stem + "_replay")
        torch.save(replay.state_dict(), replay_path)
    print(f"[checkpoint] saved step {step} -> {path}")


def _checkpoint_payload(config: Stage2Config, trainer: Stage2FpoTrainer, step: int, env_steps: int) -> dict:
    """Everything a resumed run restores; shared by mid-run and final checkpoints."""
    payload: dict = {
        "context_encoder": trainer.context_encoder.state_dict(),
        "dynamics_adapter": trainer.dynamics_adapter.state_dict(),
        "diffusion_policy": trainer.diffusion_policy.state_dict(),
        "value_model": trainer.value_model.state_dict(),
        "normalization": trainer.normalization.state_dict(),
        "step": step,
        "env_steps": env_steps,
        "config": config,
        "return_range_ema": trainer.return_range_ema,
        "context_drift_cumulative": trainer.context_drift_cumulative,
    }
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


def save_stage2_fpo_artifacts(
    config: Stage2Config,
    trainer: Stage2FpoTrainer,
    metrics: dict[str, float],
    step: int,
    env_steps: int = 0,
    replay: EpisodeReplayBuffer | None = None,
) -> None:
    dataset_tag = config.dataset_id or config.env_id
    artifact_dir = config.artifact_root / "checkpoints" / "stage2" / dataset_tag
    artifact_dir.mkdir(parents=True, exist_ok=True)

    world_model_name = Path(config.stage0_world_model_checkpoint or config.stage1_world_model_checkpoint).stem
    diffusion_name = Path(config.diffusion_pretrain_checkpoint).stem if config.diffusion_pretrain_checkpoint else "from-scratch"
    artifact_id = f"wm_fpo_{_world_model_source_tag(config)}_from-pretrain={diffusion_name}_seed{config.seed}"
    checkpoint_path = artifact_dir / f"{artifact_id}.pt"
    manifest_path = artifact_dir / f"{artifact_id}.json"

    final_payload = _checkpoint_payload(config, trainer, step, env_steps)
    final_payload["metrics"] = metrics
    torch.save(final_payload, checkpoint_path)
    if replay is not None:
        replay_path = checkpoint_path.with_stem(checkpoint_path.stem + "_replay")
        torch.save(replay.state_dict(), replay_path)
        print(f"Saved Stage 2 replay buffer ({replay.num_transitions} transitions) -> {replay_path}")

    manifest = CheckpointManifest(
        stage="stage2",
        artifact_type="policy",
        artifact_id=artifact_id,
        seed=config.seed,
        created_at=utc_timestamp(),
        env_id=config.env_id,
        dataset_id=config.dataset_id,
        model_family="fpo",
        context_length=config.context_length,
        prediction_horizon=config.prediction_horizon,
        hidden_dim=config.hidden_dim,
        upstream_checkpoint_ids=[world_model_name, diffusion_name],
        metrics_summary=metrics,
        config_path=str(config.stage0_world_model_checkpoint or config.stage1_world_model_checkpoint or ""),
    )
    manifest.to_json(manifest_path)
    print(f"Saved Stage 2 FPO checkpoint to {checkpoint_path}")
    print(f"Saved Stage 2 FPO manifest to {manifest_path}")
