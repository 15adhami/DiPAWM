"""Benchmark individual components of the Stage1 training loop.

Usage:
    python scripts/benchmark_speed.py

Times each component with CUDA events (accurate GPU wall time) and prints
a breakdown so you know exactly where the training time goes. Requires a CUDA GPU.
"""
from __future__ import annotations

import copy
import dataclasses
import time
import torch

from dipawm.config.stages import Stage1Config
from dipawm.models.policy.gaussian import GaussianPolicy
from dipawm.objectives.meanflow import MeanFlowLossConfig, MeanFlowWorldModelLoss
from dipawm.data.normalization import Normalization
from dipawm.data.schemas import ContextEncoding, WorldModelBatch
from dipawm.rollout.imagination import imagine_rollout
from dipawm.utils import resolve_device
from dipawm.utils.artifacts import build_stage1_models_from_config


# ---------------------------------------------------------------------------
# Config — mirrors defaults from Stage1Config / WMBaseConfig
# ---------------------------------------------------------------------------
OBS_DIM   = 11   # Hopper-v5
ACT_DIM   = 3
DEVICE    = resolve_device("cuda")
WARMUP    = 5    # warm-up iterations before timing (fills CUDA caches)
REPS      = 20   # timed iterations per component

cfg = Stage1Config(dataset_path=None)   # defaults only

HIDDEN    = cfg.hidden_dim
DEPTH     = cfg.adapter_depth
N_HEADS   = cfg.adapter_num_heads
CTX_LEN   = cfg.context_length
PRED_H    = cfg.prediction_horizon
BATCH     = cfg.batch_size
IMAG_B    = cfg.imagination_batch_size
IMAG_H    = cfg.imagination_horizon
MF_SCHEDULE = cfg.imagination_sampling_schedule
MF_STEPS    = len(MF_SCHEDULE) - 1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def cuda_time(fn, warmup=WARMUP, reps=REPS):
    """Return median GPU time in milliseconds for fn()."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end   = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))

    times.sort()
    return times[len(times) // 2]   # median


def make_normalization():
    return Normalization()


def make_wm_batch(batch_size=BATCH, horizon=PRED_H):
    """Fake WorldModelBatch on device."""
    hist_mask   = torch.ones(batch_size, CTX_LEN,  dtype=torch.bool, device=DEVICE)
    future_mask = torch.ones(batch_size, horizon,   dtype=torch.bool, device=DEVICE)
    return WorldModelBatch(
        history_states      = torch.randn(batch_size, CTX_LEN, OBS_DIM, device=DEVICE),
        history_actions     = torch.randn(batch_size, CTX_LEN, ACT_DIM, device=DEVICE),
        history_state_mask  = hist_mask,
        history_action_mask = hist_mask,
        future_actions      = torch.randn(batch_size, horizon, ACT_DIM, device=DEVICE),
        future_action_mask  = future_mask,
        future_target_mask  = future_mask,
        target_state_deltas = torch.randn(batch_size, horizon, OBS_DIM, device=DEVICE),
        target_rewards      = torch.randn(batch_size, horizon, 1, device=DEVICE),
        target_continuation = torch.ones(batch_size, horizon, 1, device=DEVICE),
        current_state       = torch.randn(batch_size, OBS_DIM, device=DEVICE),
    )


def sep():
    print("-" * 60)


# ---------------------------------------------------------------------------
# Build models
# ---------------------------------------------------------------------------
print(f"Device : {DEVICE}")
print(f"OBS={OBS_DIM}  ACT={ACT_DIM}  hidden={HIDDEN}  depth={DEPTH}  heads={N_HEADS}")
print(f"ctx_len={CTX_LEN}  pred_h={PRED_H}  batch={BATCH}  imag_h={IMAG_H}  mf_steps={MF_STEPS}")
sep()

ctx_enc, dyn = build_stage1_models_from_config(cfg, obs_dim=OBS_DIM, act_dim=ACT_DIM)
ctx_enc = ctx_enc.to(DEVICE).eval()
dyn = dyn.to(DEVICE).eval()

dyn_ema = copy.deepcopy(dyn)
dyn_ema.requires_grad_(False)

policy = GaussianPolicy(
    obs_dim=OBS_DIM, hidden_dim=HIDDEN, act_dim=ACT_DIM,
    log_std_min=cfg.policy_log_std_min, log_std_max=cfg.policy_log_std_max,
).to(DEVICE).eval()
policy.register_buffer('action_low',  torch.full((ACT_DIM,), -1.0, device=DEVICE))
policy.register_buffer('action_high', torch.full((ACT_DIM,),  1.0, device=DEVICE))

norm = make_normalization()
objective = MeanFlowWorldModelLoss(MeanFlowLossConfig())

# Optimizers (needed to time a real WM step)
wm_opt = torch.optim.Adam(
    list(dyn.parameters()) + list(ctx_enc.parameters()), lr=1e-4
)

n_ctx = sum(p.numel() for p in ctx_enc.parameters()) / 1e6
n_dyn = sum(p.numel() for p in dyn.parameters()) / 1e6
print(f"Context encoder : {n_ctx:.2f}M params")
print(f"Dynamics adapter: {n_dyn:.2f}M params")
sep()


# ---------------------------------------------------------------------------
# 1. Context encoder — single forward pass
# ---------------------------------------------------------------------------
hs = torch.randn(BATCH, CTX_LEN, OBS_DIM, device=DEVICE)
ha = torch.randn(BATCH, CTX_LEN, ACT_DIM, device=DEVICE)
hm = torch.ones(BATCH, CTX_LEN, dtype=torch.bool, device=DEVICE)

with torch.no_grad():
    t_ctx = cuda_time(lambda: ctx_enc(hs, ha, history_action_mask=hm))
print(f"[1] Context encoder forward      : {t_ctx:8.2f} ms   (batch={BATCH}, seq={CTX_LEN})")


# ---------------------------------------------------------------------------
# 2. Dynamics adapter — single forward pass (no JVP)
# ---------------------------------------------------------------------------
ctx_fake = ctx_enc(hs, ha, history_action_mask=hm)
z  = torch.randn(BATCH, PRED_H, OBS_DIM, device=DEVICE)
fa = torch.randn(BATCH, PRED_H, ACT_DIM, device=DEVICE)
fm = torch.ones(BATCH, PRED_H, dtype=torch.bool, device=DEVICE)
r  = torch.zeros(BATCH, device=DEVICE)
t  = torch.ones(BATCH, device=DEVICE)

with torch.no_grad():
    t_dyn = cuda_time(lambda: dyn(ctx_fake, z, fa, r, t, fm))
print(f"[2] Dynamics adapter forward     : {t_dyn:8.2f} ms   (batch={BATCH}, horizon={PRED_H})")


# ---------------------------------------------------------------------------
# 3. Finite-difference dudt (replaces JVP — avoids math-mode attention)
# ---------------------------------------------------------------------------
ctx_fake_sg = ContextEncoding(
    tokens=ctx_fake.tokens.detach(),
    pooled=ctx_fake.pooled.detach(),
    token_mask=ctx_fake.token_mask,
)

v_state = torch.randn(BATCH, PRED_H, OBS_DIM, device=DEVICE)
_fd_eps = 1e-4

def _fd_call():
    with torch.no_grad():
        u_base = dyn_ema(ctx_fake_sg, z, fa, r, t, fm).pred_state_deltas
        u_plus = dyn_ema(ctx_fake_sg, z + _fd_eps * v_state, fa, r, t + _fd_eps, fm).pred_state_deltas
        _ = (u_plus - u_base) / _fd_eps

with torch.no_grad():
    t_fd = cuda_time(_fd_call)
print(f"[3] FD dudt (2x EMA fwd, flash)  : {t_fd:8.2f} ms   (batch={BATCH}, horizon={PRED_H})")
print(f"    FD vs single dyn forward     : {t_fd / t_dyn:.1f}x")

# JVP comparison (for reference only — not used in training any more)
from torch.func import jvp as _jvp_fn
def _vel(noisy, r_, t_):
    return dyn_ema(ctx_fake_sg, noisy, fa, r_, t_, fm).pred_state_deltas
primals  = (z, r, t)
tangents = (v_state, torch.zeros_like(r), torch.ones_like(t))
def _jvp_call():
    with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
        _jvp_fn(_vel, primals, tangents)
with torch.no_grad():
    t_jvp = cuda_time(_jvp_call)
print(f"[3b] JVP math-mode (old method)  : {t_jvp:8.2f} ms   -> FD speedup: {t_jvp/t_fd:.1f}x")


# ---------------------------------------------------------------------------
# 4. Full WM training step (forward + FD + backward + optimizer)
# ---------------------------------------------------------------------------
ctx_enc.train(); dyn.train()
batch = make_wm_batch()

def _wm_step():
    losses = objective(
        context_encoder=ctx_enc,
        dynamics_adapter=dyn,
        batch=batch,
        dynamics_adapter_ema=dyn_ema,
    )
    wm_opt.zero_grad(set_to_none=True)
    losses["loss"].backward()
    torch.nn.utils.clip_grad_norm_(
        list(dyn.parameters()) + list(ctx_enc.parameters()), 1.0
    )
    wm_opt.step()

t_wm = cuda_time(_wm_step)
print(f"[4] Full WM training step        : {t_wm:8.2f} ms   (ctx_enc + dyn + 2×FD-EMA + bwd + opt)")

ctx_enc.eval(); dyn.eval()
sep()


# ---------------------------------------------------------------------------
# 5. Imagination rollout (H steps, each with MF_STEPS denoising)
# ---------------------------------------------------------------------------
imag_hs = torch.randn(IMAG_B, CTX_LEN, OBS_DIM, device=DEVICE)
imag_ha = torch.randn(IMAG_B, CTX_LEN, ACT_DIM, device=DEVICE)
imag_hm = torch.ones(IMAG_B, CTX_LEN, dtype=torch.bool, device=DEVICE)

with torch.no_grad():
    t_imag = cuda_time(lambda: imagine_rollout(
        context_encoder=ctx_enc,
        dynamics_adapter=dyn,
        gaussian_policy=policy,
        normalization=norm,
        history_states=imag_hs,
        history_actions=imag_ha,
        history_action_mask=imag_hm,
        rollout_horizon=IMAG_H,
        sampling_schedule=MF_SCHEDULE,
    ))
print(f"[5] Imagination rollout          : {t_imag:8.2f} ms   (batch={IMAG_B}, H={IMAG_H}, mf_steps={MF_STEPS})")
print(f"    Per horizon step             : {t_imag/IMAG_H:8.2f} ms")
print(f"    Context encoder calls: {IMAG_H} x {t_ctx:.1f} ms ~{IMAG_H*t_ctx:.1f} ms (expected fraction)")
sep()


# ---------------------------------------------------------------------------
# 6. Total per training step estimate
# ---------------------------------------------------------------------------
# Typical stage1 loop: 1 WM step + 1 imagination + 1 actor-critic update (grad through imag)
# Actor-critic re-uses the rollout buffer so no extra fwd needed for the policy gradient.
# Real-V regression adds ~1 context encoder call per episode boundary (rare).
t_per_step = t_wm + t_imag
steps_per_sec = 1000.0 / t_per_step
hours_250k = (250_000 / steps_per_sec) / 3600

print(f"[6] Estimated per training step  : {t_per_step:8.2f} ms")
print(f"    Steps/sec                    : {steps_per_sec:8.1f}")
print(f"    Estimated 250k steps         : {hours_250k:8.1f} hours")
sep()


# ---------------------------------------------------------------------------
# 7. Context encoder: cost scaling with sequence length
# Build a fresh encoder sized to each test length (pos_embedding is fixed-size).
# ---------------------------------------------------------------------------
print(f"Context encoder time vs sequence length (batch={BATCH}, 1 fwd pass):")
for seq in [8, 16, 32, 64, 128]:
    enc_, _ = build_stage1_models_from_config(
        dataclasses.replace(cfg, context_length=seq), obs_dim=OBS_DIM, act_dim=ACT_DIM,
    )
    enc_ = enc_.to(DEVICE).eval()
    hs_ = torch.randn(BATCH, seq, OBS_DIM, device=DEVICE)
    ha_ = torch.randn(BATCH, seq, ACT_DIM, device=DEVICE)
    hm_ = torch.ones(BATCH, seq, dtype=torch.bool, device=DEVICE)
    with torch.no_grad():
        t_ = cuda_time(lambda: enc_(hs_, ha_, history_action_mask=hm_), warmup=3, reps=10)
    print(f"  seq={seq:3d} : {t_:7.2f} ms")
    del enc_
sep()


# ---------------------------------------------------------------------------
# 8. Dynamics adapter: cost scaling with prediction horizon
# ---------------------------------------------------------------------------
print(f"Dynamics adapter time vs prediction horizon (batch={BATCH}, 1 fwd pass, no JVP):")
for h in [1, 4, 8, 16, 32, 64]:
    z_  = torch.randn(BATCH, h, OBS_DIM, device=DEVICE)
    fa_ = torch.randn(BATCH, h, ACT_DIM, device=DEVICE)
    fm_ = torch.ones(BATCH, h, dtype=torch.bool, device=DEVICE)
    _, dyn_ = build_stage1_models_from_config(
        dataclasses.replace(cfg, prediction_horizon=h), obs_dim=OBS_DIM, act_dim=ACT_DIM,
    )
    dyn_ = dyn_.to(DEVICE).eval()
    with torch.no_grad():
        t_ = cuda_time(lambda: dyn_(ctx_fake, z_, fa_, r, t, fm_), warmup=3, reps=10)
    print(f"  horizon={h:3d} : {t_:7.2f} ms")
    del dyn_

# ---------------------------------------------------------------------------
# 9a. TF32 matmul precision alone (no compile, just flip one flag)
# ---------------------------------------------------------------------------
print("TF32 matmul precision (torch.set_float32_matmul_precision('high')):")
torch.set_float32_matmul_precision("high")
with torch.no_grad():
    t_ctx_tf32 = cuda_time(lambda: ctx_enc(hs, ha, history_action_mask=hm))
    t_dyn_tf32 = cuda_time(lambda: dyn(ctx_fake, z, fa, r, t, fm))
def _wm_step_tf32():
    ctx_enc.train(); dyn.train()
    losses = objective(context_encoder=ctx_enc, dynamics_adapter=dyn, batch=batch, dynamics_adapter_ema=dyn_ema)
    wm_opt.zero_grad(set_to_none=True)
    losses["loss"].backward()
    torch.nn.utils.clip_grad_norm_(list(dyn.parameters()) + list(ctx_enc.parameters()), 1.0)
    wm_opt.step()
    ctx_enc.eval(); dyn.eval()
t_wm_tf32 = cuda_time(_wm_step_tf32)
print(f"  Context encoder TF32 : {t_ctx_tf32:.2f} ms  (was {t_ctx:.2f} ms,  {t_ctx/t_ctx_tf32:.2f}x)")
print(f"  Dynamics adapter TF32: {t_dyn_tf32:.2f} ms  (was {t_dyn:.2f} ms,  {t_dyn/t_dyn_tf32:.2f}x)")
print(f"  WM training step TF32: {t_wm_tf32:.2f} ms  (was {t_wm:.2f} ms,  {t_wm/t_wm_tf32:.2f}x)")
sep()

# ---------------------------------------------------------------------------
# 9b. torch.compile comparison
# Try cudagraphs backend (no triton needed) + TF32 matmuls.
# ---------------------------------------------------------------------------
print("torch.compile cudagraphs backend (TF32 already enabled from 9a):")
print("  First call will be slow (graph capture), times below are post-warmup.")
sep()

ctx_enc_c = torch.compile(ctx_enc, backend="cudagraphs")
dyn_c     = torch.compile(dyn,     backend="cudagraphs")
dyn_ema_c = torch.compile(dyn_ema, backend="cudagraphs")

# Reuse the same inputs from earlier sections.

# [1c] Context encoder
with torch.no_grad():
    t_ctx_c = cuda_time(lambda: ctx_enc_c(hs, ha, history_action_mask=hm))
print(f"[1c] Context encoder compiled    : {t_ctx_c:8.2f} ms   (was {t_ctx:.2f} ms,  {t_ctx/t_ctx_c:.2f}x)")

# [2c] Dynamics adapter forward
ctx_fake_c = ctx_enc_c(hs, ha, history_action_mask=hm)
with torch.no_grad():
    t_dyn_c = cuda_time(lambda: dyn_c(ctx_fake_c, z, fa, r, t, fm))
print(f"[2c] Dynamics adapter compiled   : {t_dyn_c:8.2f} ms   (was {t_dyn:.2f} ms,  {t_dyn/t_dyn_c:.2f}x)")

# [3c] FD dudt with compiled EMA model
ctx_fake_c_sg = ctx_fake_c.detach()
def _fd_c():
    with torch.no_grad():
        u_base = dyn_ema_c(ctx_fake_c_sg, z, fa, r, t, fm).pred_state_deltas
        u_plus = dyn_ema_c(ctx_fake_c_sg, z + _fd_eps * v_state, fa, r, t + _fd_eps, fm).pred_state_deltas
        _ = (u_plus - u_base) / _fd_eps
with torch.no_grad():
    t_fd_c = cuda_time(_fd_c)
print(f"[3c] FD compiled (flash)         : {t_fd_c:8.2f} ms   (was {t_fd:.2f} ms,  {t_fd/t_fd_c:.2f}x)")

# [4c] Full WM training step with compiled models
ctx_enc_c.train(); dyn_c.train()
wm_opt_c = torch.optim.Adam(
    list(dyn_c.parameters()) + list(ctx_enc_c.parameters()), lr=1e-4
)
def _wm_step_c():
    losses = objective(
        context_encoder=ctx_enc_c,
        dynamics_adapter=dyn_c,
        batch=batch,
        dynamics_adapter_ema=dyn_ema_c,
    )
    wm_opt_c.zero_grad(set_to_none=True)
    losses["loss"].backward()
    torch.nn.utils.clip_grad_norm_(
        list(dyn_c.parameters()) + list(ctx_enc_c.parameters()), 1.0
    )
    wm_opt_c.step()
t_wm_c = cuda_time(_wm_step_c)
print(f"[4c] Full WM step compiled       : {t_wm_c:8.2f} ms   (was {t_wm:.2f} ms, {t_wm/t_wm_c:.2f}x)")
ctx_enc_c.eval(); dyn_c.eval()

# [5c] Imagination rollout with compiled models
with torch.no_grad():
    t_imag_c = cuda_time(lambda: imagine_rollout(
        context_encoder=ctx_enc_c,
        dynamics_adapter=dyn_c,
        gaussian_policy=policy,
        normalization=norm,
        history_states=imag_hs,
        history_actions=imag_ha,
        history_action_mask=imag_hm,
        rollout_horizon=IMAG_H,
        sampling_schedule=MF_SCHEDULE,
    ))
print(f"[5c] Imagination compiled        : {t_imag_c:8.2f} ms   (was {t_imag:.2f} ms,  {t_imag/t_imag_c:.2f}x)")

sep()
t_per_step_c  = t_wm_c + t_imag_c
steps_per_sec_c = 1000.0 / t_per_step_c
hours_250k_c    = (250_000 / steps_per_sec_c) / 3600
print(f"[6c] Estimated per step compiled : {t_per_step_c:8.2f} ms   (was {t_wm + t_imag:.2f} ms,  {(t_wm+t_imag)/t_per_step_c:.2f}x)")
print(f"     Steps/sec compiled          : {steps_per_sec_c:8.1f}   (was {1000/(t_wm+t_imag):.1f})")
print(f"     Estimated 250k steps        : {hours_250k_c:8.1f} hours  (was {hours_250k:.1f} hours)")


print()
print("Done.")
