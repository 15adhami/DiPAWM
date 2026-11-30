from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .base import RunConfig

# Shared by Stage1Config and Stage0GaussianWarmstartConfig: Stage 1 only accepts a
# warmstart checkpoint trained with the same policy bounds and value bin count.
DEFAULT_POLICY_LOG_STD_MIN = -2.303
DEFAULT_POLICY_LOG_STD_MAX = 1.0
DEFAULT_VALUE_NUM_BINS = 255


@dataclass(slots=True)
class WMBaseConfig(RunConfig):
    """Shared hyperparameters for all world-model training stages.

    Architecture fields (encoder_*, adapter_*, context_length, prediction_horizon,
    hidden_dim) must be consistent across Stage 0/1/2 — Stage 1 loads Stage 0's
    checkpoint and Stage 2 loads Stage 1's checkpoint, so mismatches cause load
    failures.  Edit here to change all stages at once.
    """
    # Architecture — must match across all stages sharing a checkpoint
    context_length: int = 8
    prediction_horizon: int = 4
    hidden_dim: int = 512
    encoder_depth: int = 2
    encoder_num_heads: int = 4
    encoder_mlp_ratio: float = 4.0
    adapter_depth: int = 2
    adapter_num_heads: int = 4
    adapter_mlp_ratio: float = 4.0
    adapter_timestep_embed_dim: int = 256
    pooling_mode: str = "last"
    context_dropout: float = 0.1
    wm_ema_tau: float = 0.9999
    grad_clip_norm: float = 0.5
    # Reward head: 1 = scalar symlog-MSE; 255 = symlog two-hot distributional
    reward_num_bins: int = 255
    reward_label_smoothing: float = 0.01
    # Value head: symlog two-hot distributional (DreamerV3 / STORM style)
    value_num_bins: int = DEFAULT_VALUE_NUM_BINS
    value_label_smoothing: float = 0.0
    # MeanFlow loss
    flow_dudt_method: str = "fd"  # "fd" or "jvp"
    flow_path_type: str = "linear"
    flow_weighting: str = "uniform"
    flow_time_sampler: str = "logit_normal"
    flow_time_mu: float = -0.4
    flow_time_sigma: float = 1.0
    flow_ratio_r_not_equal_t: float = 0.25
    flow_adaptive_p: float = 1.0
    log_every: int = 100
    # How often (in episodes) to run the expensive per-episode diagnostics
    # ([V_diag] / [WM_acc] / [WM_term]). Set to 1 to log every episode.
    diag_every_n_episodes: int = 1
    # flow_loss threshold above which [FLOW_SPIKE] / [FLOW_SPIKE_GRAD] lines are emitted.
    # flow_loss is now normalized by obs_dim (see MeanFlowWorldModelLoss), so the old
    # "normal ~1-7 / threshold 20" calibration (tuned against the un-normalized, obs_dim-scaled
    # loss) no longer applies. This value is a rough rescale, not empirically re-validated —
    # watch the first training run's flow_loss and adjust if spikes over/under-fire.
    flow_spike_log_threshold: float = 5.0
    # Optimizer
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_weight_decay: float = 0#1e-3
    adam_eps: float = 1e-5
    device: str = "cuda"


@dataclass(slots=True)
class Stage0Config(WMBaseConfig):
    dataset_id: str = ""
    dataset_path: Path | None = None
    batch_size: int = 256
    train_steps: int = 200_000
    learning_rate: float = 1e-4
    # Loss weights — one per term in every loss sum (see MeanFlowLossConfig).
    flow_loss_weight: float = 1.0
    reward_loss_weight: float = 1.0
    continuation_loss_weight: float = 5.0
    continuation_continue_loss_weight: float = 1.0   # unused; kept for checkpoint compatibility
    continuation_terminal_loss_weight: float = 1.0  # unused; kept for checkpoint compatibility
    checkpoint_every: int = 25_000   # save a resume checkpoint every N steps (0 = off)
    resume_from_checkpoint: Path | None = None


@dataclass(slots=True)
class Stage0GaussianWarmstartConfig(RunConfig):
    dataset_id: str = ""
    dataset_path: Path | None = None
    init_world_model_checkpoint: Path | None = None
    context_length: int = 8
    hidden_dim: int = 512
    batch_size: int = 256
    train_steps: int = 50_000
    learning_rate: float = 1e-4
    log_every: int = 500
    save_every: int = 0
    eval_episodes: int = 10
    # Value model pre-training on offline partial returns (run after BC policy training).
    # Set to 0 to skip value pretraining: Stage 1 then starts with a fresh value model,
    # and the direct PG trainer rejects the checkpoint.
    value_train_steps: int = 10_000
    value_learning_rate: float = 1e-4
    value_discount: float = 0.997
    value_num_bins: int = DEFAULT_VALUE_NUM_BINS
    # Gaussian policy log_std bounds
    policy_log_std_min: float = DEFAULT_POLICY_LOG_STD_MIN
    policy_log_std_max: float = DEFAULT_POLICY_LOG_STD_MAX
    device: str = "cuda"


@dataclass(slots=True)
class Stage1Config(WMBaseConfig):
    init_world_model_checkpoint: Path | None = None
    init_gaussian_policy_checkpoint: Path | None = None
    dataset_path: Path | None = None
    dataset_id: str = ""
    batch_size: int = 256
    train_steps: int = 250_000
    world_model_learning_rate: float = 1e-4
    actor_learning_rate: float = 3e-4
    value_learning_rate: float = 3e-4
    imagination_horizon: int = 15
    imagination_batch_size: int = 256
    imagination_sampling_schedule: list[float] = field(default_factory=lambda: [1.0, 0.25, 0.0])
    discount: float = 0.997
    lambda_return: float = 0.95
    entropy_coef: float = 0.0003
    context_encoder_lr_scale: float = 1.0
    env_steps_per_train_step: int = 1
    replay_buffer_capacity: int = 100_000
    # Loss weights — one per term in every loss sum (see MeanFlowLossConfig).
    flow_loss_weight: float = 1.0
    reward_loss_weight: float = 1.0
    continuation_loss_weight: float = 5.0
    # Gaussian policy log_std bounds
    policy_log_std_min: float = DEFAULT_POLICY_LOG_STD_MIN
    policy_log_std_max: float = DEFAULT_POLICY_LOG_STD_MAX
    # Return range normalization (EMA quantile-based)
    return_range_ema_momentum: float = 0.99
    return_range_low_quantile: float = 0.05
    return_range_high_quantile: float = 0.95
    # Polyak averaging rate for the value target network.
    value_target_tau: float = 0.02
    # Weight of the slow-value regularization term in the value loss (DreamerV3 slowreg).
    slowreg: float = 1.0
    # Floor on the return-range EMA used to normalize advantages (DreamerV3 eq. 7).
    # Prevents division by very small scales when returns are near-constant.
    return_range_min_scale: float = 1.0
    # Window size for the recent-returns moving average used in logging.
    recent_returns_window: int = 20
    # Online transitions to collect before the training loop begins.
    warmup_transitions: int = 10_000
    # WM-only gradient steps to run on the collected warmup transitions before
    # the joint actor-critic loop starts.  Gives the WM a chance to adapt its
    # reward/continuation heads to the online policy's distribution before the
    # first imagination rollout.  Set to 0 to skip (default: off).
    warmup_wm_steps: int = 500
    deterministic_collection: bool = False
    checkpoint_every: int = 25_000
    resume_from_checkpoint: Path | None = None
    # World model gradient steps per actor-critic step.
    # The flow model typically needs more updates than the policy to adapt to the
    # current policy's distribution, especially early in stage 1.
    wm_updates_per_step: int = 2
    # EMA tau for the dynamics adapter used in imagination rollouts.
    # Stage 1 needs faster tracking than stage 0 (0.9999) so that imagination
    # reflects the current WM after online fine-tuning, not the stale offline model.
    stage1_wm_ema_tau: float = 0.999


@dataclass(slots=True)
class DiffusionPretrainConfig(RunConfig):
    # Context-encoder source — provide exactly one. stage1_world_model_checkpoint is the
    # normal pipeline path (Stage 1 → Diffusion Pretrain → Stage 2). init_world_model_checkpoint
    # takes a Stage 0 checkpoint directly, for ablating Stage 1 entirely (Stage 0 → Diffusion
    # Pretrain → Stage 2, skipping the online Gaussian actor-critic phase).
    stage1_world_model_checkpoint: Path | None = None
    init_world_model_checkpoint: Path | None = None
    # Provide stage1_replay_path (preferred) OR dataset_path (offline fallback).
    stage1_replay_path: Path | None = None
    dataset_path: Path | None = None
    dataset_id: str = ""
    context_length: int = 8
    prediction_horizon: int = 4
    hidden_dim: int = 512
    depth: int = 2
    num_heads: int = 8
    policy_mlp_ratio: float = 4.0
    batch_size: int = 256
    train_steps: int = 100000
    learning_rate: float = 1e-4
    grad_clip_norm: float = 0.5
    flow_matching_type: str = "linear"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_weight_decay: float = 0#1e-2
    adam_eps: float = 1e-5
    device: str = "cuda"
    checkpoint_every: int = 25_000   # save a resume checkpoint every N steps (0 = off)
    resume_from_checkpoint: Path | None = None


@dataclass(slots=True)
class Stage2Config(WMBaseConfig):
    # World-model source — provide exactly one. stage1_world_model_checkpoint is the normal
    # pipeline path. stage0_world_model_checkpoint takes a Stage 0 checkpoint directly, for
    # ablating Stage 1 entirely — pair it with a diffusion_pretrain_checkpoint that was itself
    # built from the same Stage 0 checkpoint (see DiffusionPretrainConfig.init_world_model_checkpoint).
    stage1_world_model_checkpoint: Path | None = None
    stage0_world_model_checkpoint: Path | None = None
    # Flow policy source. If set, warm-starts from a BC-pretrained Diffusion Pretrain checkpoint
    # (DPPO-style). If omitted entirely, Stage 2 starts from a freshly random-initialized
    # DiffusionPolicy (FPO-style), ablating the Diffusion Pretrain stage — the two are an
    # intentional ablation pair, not a required/optional distinction.
    diffusion_pretrain_checkpoint: Path | None = None
    policy_optimizer_backend: str = "fpo"
    # Replay bootstrap — provide stage1_replay_path (preferred: continues Stage 1's saved
    # buffer) OR dataset_path (offline fallback, for the Stage-1-ablation cold-start path).
    stage1_replay_path: Path | None = None
    dataset_path: Path | None = None
    dataset_id: str = ""
    # Capped like Stage1Config.replay_buffer_capacity; higher default since Stage 2's
    # default train_steps (500k) is 5x Stage 1's and online collection runs the whole time.
    replay_buffer_capacity: int = 500_000
    # Diffusion policy architecture (separate from WM encoder/adapter)
    policy_depth: int = 2
    policy_num_heads: int = 8
    policy_mlp_ratio: float = 4.0
    batch_size: int = 256
    train_steps: int = 500000
    world_model_learning_rate: float = 1e-4
    # Context encoder training ablation: 0.0 (default) keeps the encoder fully frozen
    # after Stage 1, matching the framework's default hypothesis that the diffusion
    # policy needs a stationary conditioning distribution (see framework_overview.md).
    # A value > 0.0 trains the encoder jointly with the dynamics adapter at
    # world_model_learning_rate * context_encoder_lr_scale, mirroring
    # Stage1Config.context_encoder_lr_scale.
    context_encoder_lr_scale: float = 0.0
    policy_learning_rate: float = 3e-4
    value_learning_rate: float = 3e-4
    # chunk_size is the atomic unit of raw env/WM steps per diffusion-policy inference
    # call — it governs real-env collection chunk size, the imagination macro-step
    # size, and Stage2FpoTrainer.chunk_span/action_horizon simultaneously.
    chunk_size: int = 4
    # imagination_chunks is the number of macro-steps (diffusion-policy calls) per
    # imagined rollout. Raw imagination horizon in WM steps is derived as
    # imagination_chunks * chunk_size, computed at call sites — there is no separate
    # raw-horizon knob.
    imagination_chunks: int = 4
    imagination_batch_size: int = 256
    discount: float = 0.995
    lambda_return: float = 0.95
    imagination_sampling_schedule: list[float] = field(default_factory=lambda: [1.0, 0.25, 0.0])
    num_policy_flow_steps: int = 10
    # Loss weights — one per term in every loss sum (see MeanFlowLossConfig).
    flow_loss_weight: float = 1.0
    reward_loss_weight: float = 1.0
    continuation_loss_weight: float = 10.0
    fpo_samples: int = 8
    fpo_clipping_epsilon: float = 0.05
    # Online collection continues throughout training (mirrors Stage1Config's
    # env_steps_per_train_step), the same way Stage 1 keeps collecting real transitions
    # while training in imagination. Each unit here is one chunk_size-sized action
    # chunk from the diffusion policy — the natural atomic unit for a chunked policy,
    # analogous to one imagination macro-step.
    real_chunks_per_train_step: int = 16
    # Training tempo as gradient steps per real env step, mirroring DreamerV3's
    # train_ratio (embodied/run/train.py: Ratio(train_ratio / batch_steps)). Split into
    # two ratios (not one) because the WM and actor run on different mechanisms — WM
    # takes one fresh-replay step per call, actor reuses one imagined buffer across
    # actor_epochs (FPO-style). wm_updates_per_step/actor_epochs below derive from
    # these so the WM:actor:env ratio can't silently desync when other knobs change.
    # 1.0/1.0 reproduces DreamerV3's dmc_proprio ratio (train_ratio=1024 / batch_steps
    # 16*64 = 1.0) for both learners.
    wm_train_ratio: float = 1.0
    actor_train_ratio: float = 1.0
    actor_minibatch_size: int = 256
    deterministic_collection: bool = False
    # Online transitions to collect (with the current, possibly random-init, diffusion
    # policy) before the training loop begins. Mirrors Stage1Config.warmup_transitions.
    warmup_transitions: int = 10_000
    # WM-only gradient steps to run on the replay buffer before the joint
    # world-model/imagination/FPO loop starts. Gives the WM a chance to adapt to the
    # online diffusion policy's distribution before the first imagined rollout —
    # otherwise a Stage 0/1 checkpoint jumps straight into imagination-based policy
    # updates with no chance to settle first. Mirrors Stage1Config.warmup_wm_steps.
    # Set to 0 to skip.
    warmup_wm_steps: int = 500
    # Polyak averaging rate for the value target network (mirrors Stage1Config.value_target_tau).
    value_target_tau: float = 0.02
    # Weight of the slow-value regularization term in the value loss (DreamerV3 slowreg).
    slowreg: float = 1.0
    # Return range normalization (EMA quantile-based), mirrors Stage1Config's fields of the
    # same name — scales advantages by a persistent EMA of the 95th-5th percentile spread of
    # value_targets (DreamerV3 retnorm/eq. 7) instead of a per-batch z-score.
    return_range_ema_momentum: float = 0.99
    return_range_low_quantile: float = 0.05
    return_range_high_quantile: float = 0.95
    # Floor on the return-range EMA used to normalize advantages (DreamerV3 eq. 7).
    return_range_min_scale: float = 1.0
    # Weight of the auxiliary dense (per-primitive-step, sub-chunk) value-regression loss,
    # added on top of the existing macro-step-level lambda-return value loss. Trains the
    # value function on intermediate in-chunk states using already-computed world-model
    # outputs at zero extra generation cost; does not affect the policy loss. Set to 0.0
    # to disable and recover the prior macro-step-only value training.
    dense_value_loss_weight: float = 1.0
    checkpoint_every: int = 25_000   # save a resume checkpoint every N steps (0 = off)
    resume_from_checkpoint: Path | None = None

    @property
    def real_steps_per_train_step(self) -> int:
        return self.real_chunks_per_train_step * self.chunk_size

    @property
    def wm_updates_per_step(self) -> int:
        return round(self.wm_train_ratio * self.real_steps_per_train_step)

    @property
    def actor_epochs(self) -> int:
        buffer_size = self.imagination_chunks * self.imagination_batch_size
        minibatches_per_epoch = -(-buffer_size // self.actor_minibatch_size)  # ceil
        target_steps = self.actor_train_ratio * self.real_steps_per_train_step
        return max(1, round(target_steps / minibatches_per_epoch))


@dataclass(slots=True)
class BaselineDsrlConfig(RunConfig):
    dataset_path: Path | None = None
    dataset_id: str = ""
    # Frozen flow policy (initialised fresh — DSRL steers it via learned noise)
    policy_hidden_dim: int = 512
    policy_depth: int = 4
    policy_num_heads: int = 8
    # SAC actor / critic
    actor_hidden_dim: int = 256
    actor_num_layers: int = 3
    critic_hidden_dim: int = 256
    critic_num_layers: int = 3
    action_magnitude: float = 1.5
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    target_entropy: float | None = None
    tau: float = 0.005
    gamma: float = 0.99
    action_horizon: int = 4
    num_policy_flow_steps: int = 8
    replay_buffer_capacity: int = 100_000
    batch_size: int = 256
    warmup_steps: int = 1000
    train_steps: int = 100_000
    collect_every: int = 1
    log_every: int = 1000
    save_every: int = 10_000
    device: str = "cuda"


@dataclass(slots=True)
class Stage2DsrlConfig(RunConfig):
    stage1_world_model_checkpoint: Path | None = None
    diffusion_pretrain_checkpoint: Path | None = None
    dataset_id: str = ""
    # SAC actor / critic
    actor_hidden_dim: int = 256
    actor_num_layers: int = 3
    critic_hidden_dim: int = 256
    critic_num_layers: int = 3
    action_magnitude: float = 1.5
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    target_entropy: float | None = None
    tau: float = 0.005
    gamma: float = 0.99
    action_horizon: int = 4
    num_policy_flow_steps: int = 8
    replay_buffer_capacity: int = 100_000
    batch_size: int = 256
    warmup_steps: int = 1000
    train_steps: int = 100_000
    collect_every: int = 1
    log_every: int = 1000
    save_every: int = 10_000
    device: str = "cuda"


@dataclass(slots=True)
class GaussianDirectPGConfig(RunConfig):
    """Diagnostic trainer: standard on-policy PPO on the real environment, no world model.

    Matches stable-baselines3 PPO:
      - Collects n_steps env steps per update (crossing episode boundaries).
      - Normalises advantages across the full n_steps batch (not per-episode).
      - Runs ppo_epochs of minibatch updates per collected batch.
      - Old log-probs are fixed at collection time.

    train_steps is the number of PPO update iterations.
    Total env steps = train_steps * n_steps.
    """
    init_world_model_checkpoint: Path | None = None
    init_gaussian_policy_checkpoint: Path | None = None
    train_steps: int = 1000           # PPO update iterations (not episode count)
    n_steps: int = 2048               # env steps collected per update
    actor_learning_rate: float = 1e-4
    value_learning_rate: float = 1e-4
    discount: float = 0.99
    gae_lambda: float = 0.95
    ppo_clip_eps: float = 0.01
    ppo_epochs: int = 1
    minibatch_size: int = 64
    entropy_coef: float = 0.01
    log_every: int = 1
    device: str = "cuda"


@dataclass(slots=True)
class GaussianSACConfig(RunConfig):
    """Diagnostic trainer: standard SAC on the real environment, no world model."""
    hidden_dim: int = 256
    num_layers: int = 3
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    target_entropy: float | None = None  # default: -act_dim
    tau: float = 0.005
    gamma: float = 0.99
    replay_buffer_capacity: int = 1_000_000
    batch_size: int = 256
    warmup_steps: int = 1_000
    train_steps: int = 300_000
    log_every: int = 1_000
    device: str = "cuda"


@dataclass(slots=True)
class EvalConfig(RunConfig):
    """Evaluation of a saved policy checkpoint in a real environment."""
    checkpoint: Path | None = None
    checkpoint_type: str = ""            # one of dipawm.eval.EVAL_CHECKPOINT_TYPES
    num_episodes: int = 10
    deterministic: bool = False
    max_steps: int | None = None         # truncate episodes after this many env steps
    num_policy_flow_steps: int = 8
    # diffusion_pretrain only: replaces the Stage 1 path stored in the checkpoint.
    stage1_checkpoint: Path | None = None
    output: Path | None = None           # where to save the results as JSON
    device: str = "cuda"


@dataclass(slots=True)
class BaselineConfig(RunConfig):
    policy_optimizer_backend: str = "dppo"


@dataclass(slots=True)
class BaselineFpoConfig(RunConfig):
    dataset_path: Path | None = None
    dataset_id: str = ""
    hidden_dim: int = 512
    depth: int = 4
    num_heads: int = 8
    train_steps: int = 1000
    policy_learning_rate: float = 1e-4
    value_learning_rate: float = 1e-4
    action_horizon: int = 4
    fpo_samples: int = 8
    fpo_clipping_epsilon: float = 0.05
    normalize_advantage: bool = True
    num_policy_flow_steps: int = 8
    episodes_per_step: int = 4
    gamma: float = 0.99
    deterministic_collection: bool = False
    device: str = "cuda"
