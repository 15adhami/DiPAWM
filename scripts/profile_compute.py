"""Profile wall-clock compute cost of the DiPA-WM pipeline (Stage 0, Stage 1, Stage 2).

Two measurements, matching how the model is actually used:

  1. Online inference (--profile inference): the only work needed at deployment
     time — encode the history window through the context encoder, then run the
     diffusion policy's flow-ODE to produce one action chunk. No dynamics-adapter
     rollout, no value model. This mirrors the real-env collection block in
     stage2_fpo_loop.py (context_encoder(...) -> diffusion_policy.sample_action_chunk(...)).
     Stage 0 has no policy (it's a world-model-only pretrain stage) so it has no
     online-inference path to profile — it's training-step-only, below.

  2. Training step (--profile training): the full per-step/per-outer-step cost
     paid during training. Stage 0 has a single train_step() (world-model gradient
     update only — no actor/critic, no imagination). Stage 1 and Stage 2 mirror the
     per-outer-step body of run_stage1 / run_stage2_fpo: world-model gradient
     updates, imagined rollout construction, and the actor/value epochs. Reported
     as separate substeps and as one combined outer step, so you can see where
     time actually goes.

Models are built fresh from Stage0Config/Stage1Config/Stage2Config via the same
builder functions the real training scripts use (build_stage0_models_from_config,
build_stage1_models_from_config, build_stage2_diffusion_policy_from_config,
initialize_stage1_components) — no checkpoint is required, since compute cost
depends on architecture and shapes, not trained weights. Training-step profiling
runs against a replay buffer filled with synthetic (random) transitions of the
right shape, for the same reason. Stage 0 and Stage 1 are each profiled fully
independently (both have real checkpoint-free builders); Stage 2 structurally
requires a world model object to build on (real Stage 2 always loads one from a
Stage 0/1 checkpoint), so it reuses a fresh, untrained copy of Stage 1's
context_encoder/dynamics_adapter as that stand-in — architecturally faithful
since Stage 2 doesn't care whether the checkpoint came from a converged run.

By default this profiles the eager (non-torch.compile) path. Pass --compile to
route the same models through maybe_compile() the same way the real training
loops do (stage1_loop.py / stage2_fpo_loop.py) before timing. maybe_compile()
is a no-op on non-Linux platforms (Triton/Inductor support on Windows is
immature), so --compile only has an effect when run on Linux — on Windows it
will silently profile eager mode anyway. torch.compile() also pays a large
one-time compilation cost on first call (and again per new input shape), so
--warmup-iters should be increased well above the eager default when using
--compile, or the first (slow) call will contaminate the warmup-discarded set
but subsequent recompiles from shape changes across substeps could still leak
into timed iterations.

Usage:
    python scripts/profile_compute.py --obs-dim 17 --act-dim 6 --stage all --profile both
    python scripts/profile_compute.py --obs-dim 17 --act-dim 6 --stage stage0 --profile training
    python scripts/profile_compute.py --obs-dim 17 --act-dim 6 --stage2-overrides chunk_size=8
    python scripts/profile_compute.py --obs-dim 17 --act-dim 6 --compile --warmup-iters 20
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import platform
import statistics
import time

import torch

from dipawm.config import Stage0Config, Stage1Config, Stage2Config
from dipawm.data import EpisodeReplayBuffer, Normalization, PolicyCondition, replay_window_to_world_model_batch
from dipawm.models.value import ValueModel
from dipawm.objectives import FpoLoss, FpoLossConfig, MeanFlowLossConfig, MeanFlowWorldModelLoss
from dipawm.trainers.stage0 import Stage0Trainer
from dipawm.trainers.stage1 import Stage1Trainer
from dipawm.trainers.stage1_init import initialize_stage1_components
from dipawm.trainers.stage1_loop import move_dataclass_tensors_to_device
from dipawm.trainers.stage2_fpo import Stage2FpoTrainer
from dipawm.utils import CompositeOptimizer, create_adamw, maybe_compile, resolve_device
from dipawm.utils.artifacts import build_stage0_models_from_config, build_stage2_diffusion_policy_from_config


def _apply_overrides(config, overrides: list[str]):
    if not overrides:
        return config
    field_types = {f.name: f.type for f in dataclasses.fields(config)}
    values = {}
    for item in overrides:
        if "=" not in item:
            raise SystemExit(f"Override must be key=value, got: {item!r}")
        key, raw = item.split("=", 1)
        if key not in field_types:
            raise SystemExit(f"{type(config).__name__} has no field {key!r}")
        current = getattr(config, key)
        if isinstance(current, bool):
            values[key] = raw.lower() in ("1", "true", "yes")
        elif isinstance(current, int):
            values[key] = int(raw)
        elif isinstance(current, float):
            values[key] = float(raw)
        else:
            values[key] = raw
    return dataclasses.replace(config, **values)


def make_synthetic_replay(obs_dim: int, act_dim: int, context_length: int, prediction_horizon: int, capacity: int, num_episodes: int = 20, episode_len: int = 200) -> EpisodeReplayBuffer:
    replay = EpisodeReplayBuffer(context_length=context_length, prediction_horizon=prediction_horizon, capacity=capacity)
    for _ in range(num_episodes):
        states = torch.randn(episode_len + 1, obs_dim)
        actions = torch.randn(episode_len, act_dim).clamp(-1.0, 1.0)
        rewards = torch.randn(episode_len)
        dones = torch.zeros(episode_len)
        dones[-1] = 1.0
        replay.add_episode(states=states, actions=actions, rewards=rewards, dones=dones)
    return replay


def time_block(fn, warmup: int, iters: int, device: torch.device) -> list[float]:
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return times


def report(name: str, times: list[float], note: str = "") -> None:
    times_ms = sorted(t * 1000.0 for t in times)
    mean = statistics.mean(times_ms)
    median = statistics.median(times_ms)
    p95 = times_ms[max(0, int(0.95 * len(times_ms)) - 1)]
    hz = 1000.0 / mean
    line = f"{name:65s} mean={mean:9.3f}ms  median={median:9.3f}ms  p95={p95:9.3f}ms  ({hz:8.1f} Hz)"
    print(line)
    if note:
        print(f"  -> {note}")


def build_stage0_pipeline(stage0_config: Stage0Config, obs_dim: int, act_dim: int, device: torch.device, compile_models: bool = False) -> Stage0Trainer:
    # Mirrors run_stage0's construction exactly: a single combined AdamW over
    # context_encoder+dynamics_adapter together (unlike Stage 1/2's separate/
    # composite optimizers), and no policy/value models exist to build or compile.
    context_encoder, dynamics_adapter = build_stage0_models_from_config(stage0_config, obs_dim=obs_dim, act_dim=act_dim)
    context_encoder = context_encoder.to(device)
    dynamics_adapter = dynamics_adapter.to(device)
    dynamics_adapter_ema = copy.deepcopy(dynamics_adapter)
    dynamics_adapter_ema.eval()
    for p in dynamics_adapter_ema.parameters():
        p.requires_grad_(False)

    if compile_models:
        # Matches stage0_pretrain.py's maybe_compile() calls exactly (same modules, same order).
        context_encoder = maybe_compile(context_encoder)
        dynamics_adapter = maybe_compile(dynamics_adapter)
        dynamics_adapter_ema = maybe_compile(dynamics_adapter_ema)

    objective = MeanFlowWorldModelLoss(MeanFlowLossConfig(
        path_type=stage0_config.flow_path_type,
        weighting=stage0_config.flow_weighting,
        time_sampler=stage0_config.flow_time_sampler,
        time_mu=stage0_config.flow_time_mu,
        time_sigma=stage0_config.flow_time_sigma,
        ratio_r_not_equal_t=stage0_config.flow_ratio_r_not_equal_t,
        adaptive_p=stage0_config.flow_adaptive_p,
        flow_loss_weight=stage0_config.flow_loss_weight,
        reward_loss_weight=stage0_config.reward_loss_weight,
        continuation_loss_weight=stage0_config.continuation_loss_weight,
        reward_num_bins=stage0_config.reward_num_bins,
        reward_label_smoothing=stage0_config.reward_label_smoothing,
        dudt_method=stage0_config.flow_dudt_method,
    ))
    optimizer = create_adamw(
        list(context_encoder.parameters()) + list(dynamics_adapter.parameters()),
        lr=stage0_config.learning_rate,
        beta1=stage0_config.adam_beta1,
        beta2=stage0_config.adam_beta2,
        weight_decay=stage0_config.adam_weight_decay,
        eps=stage0_config.adam_eps,
    )
    return Stage0Trainer(
        context_encoder=context_encoder,
        dynamics_adapter=dynamics_adapter,
        optimizer=optimizer,
        objective=objective,
        dynamics_adapter_ema=dynamics_adapter_ema,
        ema_tau=stage0_config.wm_ema_tau,
        grad_clip_norm=stage0_config.grad_clip_norm,
    )


def build_stage1_pipeline(stage1_config: Stage1Config, obs_dim: int, act_dim: int, device: torch.device, compile_models: bool = False) -> tuple[Stage1Trainer, tuple[torch.nn.Module, torch.nn.Module]]:
    init = initialize_stage1_components(stage1_config, obs_dim=obs_dim, act_dim=act_dim, normalization=Normalization())
    context_encoder = init.context_encoder.to(device)
    dynamics_adapter = init.dynamics_adapter.to(device)
    gaussian_policy = init.gaussian_policy.to(device)
    value_model = init.value_model.to(device)
    value_target_model = copy.deepcopy(value_model)
    value_target_model.eval()
    for p in value_target_model.parameters():
        p.requires_grad_(False)
    dynamics_adapter_ema = copy.deepcopy(dynamics_adapter)
    dynamics_adapter_ema.eval()
    for p in dynamics_adapter_ema.parameters():
        p.requires_grad_(False)

    # Snapshot raw (uncompiled) copies for Stage 2 to build on, taken before
    # compiling below — deep-copying an already torch.compile()d module is
    # fragile, and a real checkpoint would only ever contain raw state anyway.
    wm_snapshot = (copy.deepcopy(context_encoder), copy.deepcopy(dynamics_adapter))

    if compile_models:
        # Matches stage1_loop.py's maybe_compile() calls exactly (same modules, same order).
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
        wm_ema_tau=stage1_config.stage1_wm_ema_tau,
        gaussian_policy=gaussian_policy,
        value_model=value_model,
        normalization=init.normalization.to(device),
        world_model_objective=MeanFlowWorldModelLoss(MeanFlowLossConfig(
            path_type=stage1_config.flow_path_type,
            weighting=stage1_config.flow_weighting,
            time_sampler=stage1_config.flow_time_sampler,
            time_mu=stage1_config.flow_time_mu,
            time_sigma=stage1_config.flow_time_sigma,
            ratio_r_not_equal_t=stage1_config.flow_ratio_r_not_equal_t,
            adaptive_p=stage1_config.flow_adaptive_p,
            flow_loss_weight=stage1_config.flow_loss_weight,
            reward_loss_weight=stage1_config.reward_loss_weight,
            continuation_loss_weight=stage1_config.continuation_loss_weight,
            reward_num_bins=stage1_config.reward_num_bins,
            reward_label_smoothing=stage1_config.reward_label_smoothing,
            dudt_method=stage1_config.flow_dudt_method,
        )),
        world_model_optimizer=CompositeOptimizer([
            create_adamw(dynamics_adapter.parameters(), lr=stage1_config.world_model_learning_rate, beta1=stage1_config.adam_beta1, beta2=stage1_config.adam_beta2, weight_decay=stage1_config.adam_weight_decay, eps=stage1_config.adam_eps),
            create_adamw(context_encoder.parameters(), lr=stage1_config.world_model_learning_rate * stage1_config.context_encoder_lr_scale, beta1=stage1_config.adam_beta1, beta2=stage1_config.adam_beta2, weight_decay=stage1_config.adam_weight_decay, eps=stage1_config.adam_eps),
        ]),
        policy_optimizer=create_adamw(gaussian_policy.parameters(), lr=stage1_config.actor_learning_rate, beta1=stage1_config.adam_beta1, beta2=stage1_config.adam_beta2, weight_decay=stage1_config.adam_weight_decay, eps=stage1_config.adam_eps),
        value_optimizer=create_adamw(value_model.parameters(), lr=stage1_config.value_learning_rate, beta1=stage1_config.adam_beta1, beta2=stage1_config.adam_beta2, weight_decay=stage1_config.adam_weight_decay, eps=stage1_config.adam_eps),
        value_target_model=value_target_model,
        value_target_tau=stage1_config.value_target_tau,
        slowreg=stage1_config.slowreg,
        grad_clip_norm=stage1_config.grad_clip_norm,
        flow_spike_log_threshold=stage1_config.flow_spike_log_threshold,
        discount=stage1_config.discount,
        lambda_return=stage1_config.lambda_return,
        entropy_coef=stage1_config.entropy_coef,
        return_range_ema_momentum=stage1_config.return_range_ema_momentum,
        return_range_low_quantile=stage1_config.return_range_low_quantile,
        return_range_high_quantile=stage1_config.return_range_high_quantile,
        return_range_min_scale=stage1_config.return_range_min_scale,
    )
    return trainer, wm_snapshot


def build_stage2_pipeline(stage2_config: Stage2Config, stage1_config: Stage1Config, wm_snapshot: tuple[torch.nn.Module, torch.nn.Module], obs_dim: int, act_dim: int, device: torch.device, compile_models: bool = False) -> Stage2FpoTrainer:
    # Stage 2 always builds on top of a pretrained Stage 0/1 world model — reuse a
    # detached copy of Stage 1's raw (uncompiled) context_encoder/dynamics_adapter
    # as a stand-in for "the checkpoint Stage 2 would normally load" (stage1_config
    # is exactly what such a checkpoint's embedded config would contain). Stage 2
    # compiles its own copies independently below, matching how a freshly loaded
    # checkpoint (raw state_dict) would be compiled after loading.
    snapshot_context_encoder, snapshot_dynamics_adapter = wm_snapshot
    context_encoder = copy.deepcopy(snapshot_context_encoder).to(device)
    dynamics_adapter = copy.deepcopy(snapshot_dynamics_adapter).to(device)
    diffusion_policy = build_stage2_diffusion_policy_from_config(stage2_config, obs_dim=obs_dim, act_dim=act_dim).to(device)
    value_model = ValueModel(obs_dim=obs_dim, hidden_dim=stage1_config.hidden_dim, num_bins=stage1_config.value_num_bins, label_smoothing=stage1_config.value_label_smoothing).to(device)
    value_target_model = copy.deepcopy(value_model)
    value_target_model.eval()
    for p in value_target_model.parameters():
        p.requires_grad_(False)
    normalization = Normalization()

    if compile_models:
        # Matches stage2_fpo_loop.py's maybe_compile() calls exactly (same modules, same order).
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
            path_type=stage2_config.flow_path_type,
            weighting=stage2_config.flow_weighting,
            time_sampler=stage2_config.flow_time_sampler,
            time_mu=stage2_config.flow_time_mu,
            time_sigma=stage2_config.flow_time_sigma,
            ratio_r_not_equal_t=stage2_config.flow_ratio_r_not_equal_t,
            adaptive_p=stage2_config.flow_adaptive_p,
            flow_loss_weight=stage2_config.flow_loss_weight,
            reward_loss_weight=stage2_config.reward_loss_weight,
            continuation_loss_weight=stage2_config.continuation_loss_weight,
            reward_num_bins=stage2_config.reward_num_bins,
            reward_label_smoothing=stage2_config.reward_label_smoothing,
            dudt_method=stage2_config.flow_dudt_method,
        )),
        world_model_optimizer=create_adamw(dynamics_adapter.parameters(), lr=stage2_config.world_model_learning_rate, beta1=stage2_config.adam_beta1, beta2=stage2_config.adam_beta2, weight_decay=stage2_config.adam_weight_decay, eps=stage2_config.adam_eps),
        fpo_loss=FpoLoss(FpoLossConfig(clipping_epsilon=stage2_config.fpo_clipping_epsilon, normalize_advantage=False), normalization=normalization),
        policy_optimizer=create_adamw(diffusion_policy.parameters(), lr=stage2_config.policy_learning_rate, beta1=stage2_config.adam_beta1, beta2=stage2_config.adam_beta2, weight_decay=stage2_config.adam_weight_decay, eps=stage2_config.adam_eps),
        value_optimizer=create_adamw(value_model.parameters(), lr=stage2_config.value_learning_rate, beta1=stage2_config.adam_beta1, beta2=stage2_config.adam_beta2, weight_decay=stage2_config.adam_weight_decay, eps=stage2_config.adam_eps),
        value_target_model=value_target_model,
        value_target_tau=stage2_config.value_target_tau,
        slowreg=stage2_config.slowreg,
        return_range_ema_momentum=stage2_config.return_range_ema_momentum,
        return_range_low_quantile=stage2_config.return_range_low_quantile,
        return_range_high_quantile=stage2_config.return_range_high_quantile,
        return_range_min_scale=stage2_config.return_range_min_scale,
        dense_value_loss_weight=stage2_config.dense_value_loss_weight,
        flow_spike_log_threshold=stage2_config.flow_spike_log_threshold,
        grad_clip_norm=stage2_config.grad_clip_norm,
        discount=stage2_config.discount,
        chunk_span=stage2_config.chunk_size,
        action_horizon=stage2_config.chunk_size,
        lambda_return=stage2_config.lambda_return,
        train_context_encoder=False,
    )
    trainer.freeze_context_encoder()
    return trainer


def profile_stage2_inference(trainer: Stage2FpoTrainer, stage1_config: Stage1Config, stage2_config: Stage2Config, obs_dim: int, act_dim: int, device: torch.device, warmup: int, iters: int) -> None:
    trainer.context_encoder.eval()
    trainer.diffusion_policy.eval()
    hist_s = torch.randn(1, stage1_config.context_length, obs_dim, device=device)
    hist_a = torch.randn(1, stage1_config.context_length, act_dim, device=device)
    hist_m = torch.ones(1, stage1_config.context_length, dtype=torch.bool, device=device)
    cur_s = torch.randn(1, obs_dim, device=device)

    def _step():
        with torch.no_grad():
            ctx = trainer.context_encoder(trainer.normalization.normalize_obs(hist_s), hist_a, history_action_mask=hist_m)
            cond = PolicyCondition(context=ctx, current_state=trainer.normalization.normalize_obs(cur_s))
            trainer.diffusion_policy.sample_action_chunk(
                condition=cond,
                horizon=stage2_config.chunk_size,
                num_steps=stage2_config.num_policy_flow_steps,
                deterministic=False,
            )

    times = time_block(_step, warmup, iters, device)
    mean_s = statistics.mean(times)
    report(
        f"[stage2] online inference: encode + {stage2_config.chunk_size}-action chunk ({stage2_config.num_policy_flow_steps} flow steps)",
        times,
        note=f"effective control rate: {stage2_config.chunk_size / mean_s:.1f} actions/sec (chunk covers {stage2_config.chunk_size} env steps before the next inference call)",
    )


def profile_stage1_inference(trainer: Stage1Trainer, stage1_config: Stage1Config, obs_dim: int, act_dim: int, device: torch.device, warmup: int, iters: int) -> None:
    """Stage 1's single-step Gaussian policy, profiled for comparison against the chunked Stage 2 policy."""
    trainer.context_encoder.eval()
    trainer.gaussian_policy.eval()
    hist_s = torch.randn(1, stage1_config.context_length, obs_dim, device=device)
    hist_a = torch.randn(1, stage1_config.context_length, act_dim, device=device)
    hist_m = torch.ones(1, stage1_config.context_length, dtype=torch.bool, device=device)
    cur_s = torch.randn(1, obs_dim, device=device)

    def _step():
        with torch.no_grad():
            ctx = trainer.context_encoder(trainer.normalization.normalize_obs(hist_s), hist_a, history_action_mask=hist_m)
            cond = PolicyCondition(context=ctx, current_state=trainer.normalization.normalize_obs(cur_s))
            trainer.gaussian_policy.sample(cond, deterministic=False)

    times = time_block(_step, warmup, iters, device)
    report("[stage1] online inference: encode + single-step Gaussian action (reference only, not the deployed policy)", times)


def profile_stage0_training_step(trainer: Stage0Trainer, replay: EpisodeReplayBuffer, stage0_config: Stage0Config, normalization: Normalization, device: torch.device, warmup: int, iters: int) -> None:
    # Stage 0 has no substeps — a single train_step() is the entire per-step cost
    # (no imagination, no actor/critic). Stage0Trainer has no normalization field
    # of its own (unlike Stage1/Stage2Trainer), so it's passed in separately here.
    def _step():
        window = replay.sample_window(batch_size=stage0_config.batch_size)
        window = move_dataclass_tensors_to_device(window, device)
        wm_batch = replay_window_to_world_model_batch(window, normalization=normalization)
        trainer.train_step(wm_batch)

    report(
        f"[stage0] train_step (world model only, batch={stage0_config.batch_size})",
        time_block(_step, warmup, iters, device),
    )


def profile_stage1_training_step(trainer: Stage1Trainer, replay: EpisodeReplayBuffer, stage1_config: Stage1Config, device: torch.device, warmup: int, iters: int) -> None:
    def _wm_step():
        window = replay.sample_window(batch_size=stage1_config.batch_size)
        window = move_dataclass_tensors_to_device(window, device)
        wm_batch = replay_window_to_world_model_batch(window, normalization=trainer.normalization)
        trainer.update_world_model(wm_batch)

    def _imagination_and_update():
        window = replay.sample_window(batch_size=stage1_config.imagination_batch_size)
        window = move_dataclass_tensors_to_device(window, device)
        imagination_buffer = trainer.build_imagination_buffer(
            history_states=window.history_states,
            history_actions=window.history_actions,
            history_action_mask=window.history_action_mask,
            rollout_horizon=stage1_config.imagination_horizon,
            sampling_schedule=stage1_config.imagination_sampling_schedule,
        )
        annotated = trainer.annotate_imagination_batch(imagination_buffer.as_batch())
        trainer.update_actor_and_value(annotated)

    def _full_outer_step():
        for _ in range(stage1_config.wm_updates_per_step):
            _wm_step()
        _imagination_and_update()

    report(
        f"[stage1] WM update (single gradient step, batch={stage1_config.batch_size})",
        time_block(_wm_step, warmup, iters, device),
    )
    report(
        f"[stage1] imagination rollout + actor/value update (horizon={stage1_config.imagination_horizon}, batch={stage1_config.imagination_batch_size})",
        time_block(_imagination_and_update, warmup, iters, device),
    )
    report(
        f"[stage1] full outer training step ({stage1_config.wm_updates_per_step} WM updates + imagination/actor/value)",
        time_block(_full_outer_step, warmup, max(5, iters // 5), device),
    )


def profile_stage2_training_step(trainer: Stage2FpoTrainer, replay: EpisodeReplayBuffer, stage2_config: Stage2Config, device: torch.device, warmup: int, iters: int) -> None:
    def _wm_step():
        window = replay.sample_window(batch_size=stage2_config.batch_size)
        window = move_dataclass_tensors_to_device(window, device)
        wm_batch = replay_window_to_world_model_batch(window, normalization=trainer.normalization)
        trainer.update_world_model(wm_batch)

    def _rollout_and_update():
        window = replay.sample_window(batch_size=stage2_config.imagination_batch_size)
        window = move_dataclass_tensors_to_device(window, device)
        rollout, dense_value_batch = trainer.build_stage2_rollout(
            history_states=window.history_states,
            history_actions=window.history_actions,
            history_action_mask=window.history_action_mask,
            macro_steps=stage2_config.imagination_chunks,
            chunk_size=stage2_config.chunk_size,
            fpo_samples=stage2_config.fpo_samples,
            sampling_schedule=stage2_config.imagination_sampling_schedule,
            num_policy_flow_steps=stage2_config.num_policy_flow_steps,
        )
        annotated = trainer.annotate_rollout(rollout)
        trainer.run_policy_value_epochs(annotated, epochs=stage2_config.actor_epochs, minibatch_size=stage2_config.actor_minibatch_size)
        trainer.update_dense_value(dense_value_batch)

    def _full_outer_step():
        for _ in range(stage2_config.wm_updates_per_step):
            _wm_step()
        _rollout_and_update()

    report(
        f"[stage2] WM update (single gradient step, batch={stage2_config.batch_size})",
        time_block(_wm_step, warmup, iters, device),
    )
    report(
        f"[stage2] imagination rollout + FPO + dense value ({stage2_config.imagination_chunks} macro-steps x {stage2_config.imagination_batch_size} batch, {stage2_config.actor_epochs} actor epochs)",
        time_block(_rollout_and_update, warmup, iters, device),
    )
    report(
        f"[stage2] full outer training step ({stage2_config.wm_updates_per_step} WM updates + rollout/FPO)",
        time_block(_full_outer_step, warmup, max(5, iters // 5), device),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--obs-dim", type=int, required=True)
    parser.add_argument("--act-dim", type=int, required=True)
    parser.add_argument("--device", default="cuda", help="Torch device to profile on, e.g. cuda, cuda:1 or cpu.")
    parser.add_argument("--stage", choices=["stage0", "stage1", "stage2", "all"], default="all")
    parser.add_argument("--profile", choices=["inference", "training", "both"], default="both")
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--stage0-overrides", nargs="*", default=[], help="Stage0Config field=value pairs, e.g. hidden_dim=256")
    parser.add_argument("--stage1-overrides", nargs="*", default=[], help="Stage1Config field=value pairs, e.g. hidden_dim=256")
    parser.add_argument("--stage2-overrides", nargs="*", default=[], help="Stage2Config field=value pairs, e.g. chunk_size=8")
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Route models through maybe_compile() before timing, same as the real training loops. "
             "No-op on non-Linux platforms (maybe_compile() only compiles on Linux). Increase "
             "--warmup-iters when set, since torch.compile() pays a large one-time compile cost "
             "on the first call that must be absorbed by warmup, not counted in the timed iterations.",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)
    stage0_config = _apply_overrides(Stage0Config(), args.stage0_overrides)
    stage1_config = _apply_overrides(Stage1Config(dataset_path="unused"), args.stage1_overrides)
    stage2_config = _apply_overrides(Stage2Config(), args.stage2_overrides)
    # Keep the replay window shape consistent across all three stages' configs and
    # the shared synthetic buffer built below.
    stage0_config = dataclasses.replace(stage0_config, context_length=stage1_config.context_length, prediction_horizon=stage1_config.prediction_horizon)
    stage2_config = dataclasses.replace(stage2_config, context_length=stage1_config.context_length, prediction_horizon=stage1_config.prediction_horizon)

    print(f"device={device}  obs_dim={args.obs_dim}  act_dim={args.act_dim}")
    print(f"stage0: hidden_dim={stage0_config.hidden_dim} context_length={stage0_config.context_length} batch_size={stage0_config.batch_size}")
    print(f"stage1: hidden_dim={stage1_config.hidden_dim} context_length={stage1_config.context_length} imagination_horizon={stage1_config.imagination_horizon} wm_updates_per_step={stage1_config.wm_updates_per_step}")
    print(f"stage2: hidden_dim={stage2_config.hidden_dim} chunk_size={stage2_config.chunk_size} imagination_chunks={stage2_config.imagination_chunks} num_policy_flow_steps={stage2_config.num_policy_flow_steps} wm_updates_per_step={stage2_config.wm_updates_per_step} actor_epochs={stage2_config.actor_epochs}")
    if args.compile:
        if platform.system() != "Linux":
            print(f"(--compile set, but maybe_compile() is a no-op on {platform.system()} — profiling eager mode anyway)")
        else:
            print("(--compile set — models routed through maybe_compile() before timing; first call(s) absorb compilation cost during warmup)")
    else:
        print("(eager mode — maybe_compile() is not applied; pass --compile to profile the compiled path)")
    print()

    stage0_trainer = None
    if args.stage in ("stage0", "all"):
        stage0_trainer = build_stage0_pipeline(stage0_config, args.obs_dim, args.act_dim, device, compile_models=args.compile)

    stage1_trainer = None
    wm_snapshot = None
    if args.stage in ("stage1", "all"):
        stage1_trainer, wm_snapshot = build_stage1_pipeline(stage1_config, args.obs_dim, args.act_dim, device, compile_models=args.compile)

    stage2_trainer = None
    if args.stage in ("stage2", "all"):
        if wm_snapshot is None:
            # Stage 2 needs a world model to build on even when only Stage 2 is profiled.
            # Its own trainer/inference paths aren't profiled in that case, so it never
            # needs to be compiled — only Stage 2's copies below do.
            _, wm_snapshot = build_stage1_pipeline(stage1_config, args.obs_dim, args.act_dim, device, compile_models=False)
        stage2_trainer = build_stage2_pipeline(stage2_config, stage1_config, wm_snapshot, args.obs_dim, args.act_dim, device, compile_models=args.compile)

    if args.profile in ("inference", "both"):
        print("--- online inference ---")
        if args.stage in ("stage0", "all"):
            print("[stage0] no online-inference path — Stage 0 is world-model-only pretrain (no policy)")
        if args.stage in ("stage1", "all"):
            profile_stage1_inference(stage1_trainer, stage1_config, args.obs_dim, args.act_dim, device, args.warmup_iters, args.iters)
        if args.stage in ("stage2", "all"):
            profile_stage2_inference(stage2_trainer, stage1_config, stage2_config, args.obs_dim, args.act_dim, device, args.warmup_iters, args.iters)
        print()

    if args.profile in ("training", "both"):
        print("--- training step ---")
        replay = make_synthetic_replay(
            args.obs_dim, args.act_dim,
            context_length=stage1_config.context_length,
            prediction_horizon=stage1_config.prediction_horizon,
            capacity=max(stage1_config.replay_buffer_capacity, stage2_config.replay_buffer_capacity),
        )
        if args.stage in ("stage0", "all"):
            profile_stage0_training_step(stage0_trainer, replay, stage0_config, Normalization(), device, args.warmup_iters, args.iters)
        if args.stage in ("stage1", "all"):
            profile_stage1_training_step(stage1_trainer, replay, stage1_config, device, args.warmup_iters, args.iters)
        if args.stage in ("stage2", "all"):
            profile_stage2_training_step(stage2_trainer, replay, stage2_config, device, args.warmup_iters, args.iters)


if __name__ == "__main__":
    main()
