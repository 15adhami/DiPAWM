# DiPA-WM

DiPA-WM: Diffusion Policy Adaptation with Continual World Modeling.

Project design notes live in:

- `docs/framework_overview.md`
- `docs/implementation_plan.md`
- `docs/progress_report.md`
- `docs/setup.md`

---

## Pipeline Overview

```
Data prep  →  Stage 0 (WM offline pretrain)  →  Stage 0b (Gaussian BC warmstart)
           →  Stage 1 (online Gaussian AC in imagination)
           →  Diffusion Pretrain (frozen context, flow policy BC)
           →  Stage 2 FPO  |  Stage 2 DSRL
```

**Stage 1 ablation path** — Diffusion Pretrain and Stage 2 FPO can each source their context
encoder / world model directly from a **Stage 0** checkpoint instead of a Stage 1 checkpoint,
skipping the online Gaussian actor-critic phase entirely:

```
Data prep  →  Stage 0 (WM offline pretrain)  →  Diffusion Pretrain (frozen Stage 0 context)  →  Stage 2 FPO
```

Pass `--init-world-model-checkpoint` (Diffusion Pretrain) or `--stage0-world-model-checkpoint`
(Stage 2 FPO) instead of `--stage1-world-model-checkpoint`. Note the Stage 0 checkpoint has no
pretrained value model, so Stage 2's value model starts from scratch on this path (Stage 0b's
Gaussian BC value-model warmstart is Stage-1-only for now).

Baselines (no world model): **Baseline FPO**, **Baseline DSRL**

---

## Scripts

All scripts are run from the project root. Common flags shared by most scripts:

| Flag | Default | Description |
|------|---------|-------------|
| `--env-id` | varies | Gymnasium environment ID (e.g. `Walker2d-v4`) |
| `--seed` | `0` | Global random seed |
| `--device` | `cuda` | `cuda`, `cuda:N` or `cpu`. Asking for a GPU that PyTorch cannot use is an error; there is no CPU fallback |
| `--experiment-name` | `"experiment"` | Label used in run/checkpoint paths |
| `--artifact-root` | `artifacts` | Root directory for saved checkpoints |
| `--output-root` | `runs` | Root directory for run logs |

---

### 1. Data Preparation — `convert_d4rl.py`

Converts a D4RL or minari offline dataset to the DiPA-WM `.pt` episode format.
Loading priority: `d4rl` package → `minari` fallback → raw HDF5.

```bash
# From a D4RL / minari environment name:
python scripts/convert_d4rl.py \
    --env-id hopper-medium-v2 \
    --output data/hopper-medium-v2.pt

# From a D4RL HDF5 file directly (no d4rl package needed):
python scripts/convert_d4rl.py \
    --hdf5-path ~/.d4rl/datasets/hopper-medium-v2.hdf5 \
    --output data/hopper-medium-v2.pt
```

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--env-id` | one of | — | D4RL / minari environment ID |
| `--hdf5-path` | one of | — | Path to a raw D4RL HDF5 file (mutually exclusive with `--env-id`) |
| `--output` | yes | — | Output path for the `.pt` file |
| `--min-episode-length` | no | `2` | Drop episodes shorter than N steps |

Output `.pt` format: `{"episodes": [...], "metadata": {...}}`. Each episode has `states [T+1, obs_dim]`, `actions [T, act_dim]`, `rewards [T]`, `dones [T]`. Only true terminations are `done=1`; timeouts are `done=0`.

---

### 2. Stage 0 — World Model Offline Pretraining — `pretrain_world_model.py`

Trains a transformer context encoder + world model on offline data.

```bash
python scripts/pretrain_world_model.py \
    --dataset-path data/hopper-medium-v0.pt \
    --env-id hopper-medium-v4 \
    --train-steps 200000 \
    --experiment-name stage0_hopper
```

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--dataset-path` | yes | — | Path to `.pt` offline dataset |
| `--dataset-id` | no | `""` | Optional tag for checkpoint naming |
| `--env-id` | no | `""` | Environment label |
| `--experiment-name` | no | `"experiment"` | Run label |
| `--seed` | no | `0` | |
| `--context-length` | no | `8` | History window length fed to the context encoder |
| `--prediction-horizon` | no | `4` | Action chunk length predicted by the world model |
| `--hidden-dim` | no | `512` | Transformer hidden dimension |
| `--encoder-depth` | no | `3` | Context encoder transformer depth |
| `--encoder-num-heads` | no | `4` | Context encoder attention heads |
| `--adapter-depth` | no | `3` | Dynamics adapter (world-model predictor) transformer depth |
| `--adapter-num-heads` | no | `4` | Dynamics adapter attention heads |
| `--batch-size` | no | `256` | |
| `--train-steps` | no | `200000` | |
| `--learning-rate` | no | `1e-4` | |
| `--reward-loss-weight` | no | `1.0` | Weight of the reward loss term |
| `--wm-ema-tau` | no | `0.9999` | EMA tau for the offline dynamics adapter |
| `--grad-clip-norm` | no | `0.5` | |
| `--log-every` | no | `100` | Print loss every N steps |
| `--checkpoint-every` | no | `25000` | Save a resume checkpoint every N steps (0 = off) |
| `--resume-from-checkpoint` | no | — | Resume from `<output-root>/<experiment-name>/seed<seed>/resume_checkpoints/step<N>.pt`; pass the same other flags as the original run |
| `--device` | no | `"cuda"` | |
| `--artifact-root` | no | `"artifacts"` | |
| `--output-root` | no | `"runs"` | |

---

### 3. Stage 0b — Gaussian BC Warmstart — `pretrain_gaussian_policy.py`

Behaviour-clones a Gaussian policy on offline data using a **frozen** Stage 0 context encoder. The output checkpoint is used to warm-start Stage 1's actor and value model.

The checkpoint records its settings. Stage 1 rejects it if `policy_log_std_min`, `policy_log_std_max` or `value_num_bins` differ from its own (the two configs share these defaults). It also rejects a checkpoint that lacks a value model, such as a `--save-every` mid-run save, unless value pretraining was switched off (`--value-train-steps 0`). Checkpoints written without saved settings must be retrained.

```bash
python scripts/pretrain_gaussian_policy.py \
    --env-id hopper-medium-v2 \
    --dataset-path data/hopper-medium-v0.pt \
    --init-world-model-checkpoint artifacts/checkpoints/stage0/hopper-medium-v2/stage0_seed0.pt \
    --train-steps 10000 \
    --experiment-name stage0_warmstart_hopper
```

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--dataset-path` | yes | — | Path to `.pt` offline dataset |
| `--init-world-model-checkpoint` | yes | — | Path to Stage 0 checkpoint (`.pt`) |
| `--env-id` | no | `""` | Environment ID |
| `--experiment-name` | no | `"experiment"` | |
| `--dataset-id` | no | `""` | |
| `--seed` | no | `0` | |
| `--context-length` | no | `8` | Must match the Stage 0 checkpoint |
| `--hidden-dim` | no | `512` | Must match the Stage 0 checkpoint |
| `--batch-size` | no | `256` | |
| `--train-steps` | no | `10000` | |
| `--learning-rate` | no | `1e-4` | |
| `--log-every` | no | `500` | Print loss every N steps |
| `--save-every` | no | `0` | Save intermediate checkpoints every N steps (0 = end only) |
| `--eval-episodes` | no | `10` | Episodes used for periodic policy eval |
| `--value-train-steps` | no | `10000` | Offline value-model pretraining steps (0 = skip) |
| `--value-learning-rate` | no | `1e-4` | |
| `--value-discount` | no | `0.997` | |
| `--device` | no | `"cuda"` | |
| `--artifact-root` | no | `"artifacts"` | |
| `--output-root` | no | `"runs"` | |

---

### 4. Stage 1 — Online Gaussian Actor-Critic — `train_stage1.py`

Fine-tunes the world model and trains a Gaussian actor-critic in imagination, optionally collecting real environment rollouts.

```bash
python scripts/train_stage1.py \
    --init-world-model-checkpoint artifacts/checkpoints/stage0/hopper-medium-v4/stage0_seed0.pt \
    --init-gaussian-policy-checkpoint artifacts/checkpoints/stage0/hopper-medium-v4/gaussian_bc_seed0.pt \
    --dataset-path data/hopper-medium-v0.pt \
    --env-id Hopper-v4 \
    --train-steps 500000 \
    --online-collect-episodes-per-step 1 \
    --experiment-name stage1_hopper
```

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--init-world-model-checkpoint` | no | — | Stage 0 checkpoint (`.pt`); omit to train the world model from scratch |
| `--dataset-path` | yes | — | Path to `.pt` offline dataset (used to seed the replay buffer) |
| `--init-gaussian-policy-checkpoint` | no | — | Stage 0b warmstart checkpoint (omit to init from scratch) |
| `--resume-from-checkpoint` | no | — | Continue training from a mid-run or final Stage 1 checkpoint; its `_replay.pt` file must be in the same folder. Skips warmup. `--train-steps` is the total, so it must exceed the steps already completed |
| `--dataset-id` | no | `""` | |
| `--env-id` | no | `""` | |
| `--experiment-name` | no | `"experiment"` | |
| `--seed` | no | `0` | |
| `--context-length` | no | `8` | |
| `--prediction-horizon` | no | `4` | |
| `--hidden-dim` | no | `512` | |
| `--batch-size` | no | `256` | |
| `--train-steps` | no | `250000` | |
| `--world-model-learning-rate` | no | `1e-4` | |
| `--actor-learning-rate` | no | `3e-4` | |
| `--value-learning-rate` | no | `3e-4` | |
| `--context-encoder-lr-scale` | no | `1.0` | Multiplier on the WM learning rate applied to the context encoder |
| `--imagination-horizon` | no | `15` | Rollout length inside the world model |
| `--imagination-batch-size` | no | `256` | |
| `--imagination-sampling-schedule` | no | `1.0 0.25 0.0` | Stochastic-sampling fraction schedule for imagined transitions |
| `--discount` | no | `0.997` | |
| `--lambda-return` | no | `0.95` | TD(λ) mixing coefficient |
| `--entropy-coef` | no | `0.0003` | Entropy regularisation weight |
| `--reward-loss-weight` | no | `1.0` | |
| `--log-every` | no | `100` | |
| `--env-steps-per-train-step` | no | `1` | |
| `--replay-buffer-capacity` | no | `100000` | |
| `--warmup-transitions` | no | `10000` | Online transitions to collect before the training loop begins |
| `--warmup-wm-steps` | no | `500` | WM-only gradient steps on warmup transitions before joint actor-critic training starts |
| `--wm-ema-tau` | no | `0.9999` | |
| `--grad-clip-norm` | no | `0.5` | |
| `--value-target-tau` | no | `0.02` | Polyak averaging rate for the value target network |
| `--return-range-min-scale` | no | `1.0` | |
| `--flow-loss-weight` | no | `1.0` | |
| `--continuation-loss-weight` | no | `5.0` | |
| `--continuation-continue-loss-weight` | no | `1.0` | Unused; kept for checkpoint compatibility |
| `--continuation-terminal-loss-weight` | no | `1.0` | Unused; kept for checkpoint compatibility |
| `--recent-returns-window` | no | `20` | Window size for the recent-returns moving average used in logging |
| `--deterministic-collection` | no | flag | Use deterministic actor for real rollouts |
| `--checkpoint-every` | no | `25000` | Save a resume checkpoint every N steps (0 = off) |
| `--device` | no | `"cuda"` | |

---

### 5. Diffusion Pretrain — `pretrain_diffusion.py`

Behaviour-clones a flow-matching diffusion policy on offline data using a **frozen** context encoder,
sourced from either a Stage 1 checkpoint (normal pipeline) or a Stage 0 checkpoint (ablates Stage 1).

The replay buffer used to source training episodes comes from `--stage1-replay-path` (preferred:
continues Stage 1's own saved buffer) or `--dataset-path` (offline fallback, only for the
Stage-1-ablation path where there is no Stage 1 buffer to inherit) — exactly one of the two must be
given.

```bash
python scripts/pretrain_diffusion.py \
    --stage1-world-model-checkpoint artifacts/checkpoints/stage1/hopper-medium-v2/stage1_seed0.pt \
    --stage1-replay-path artifacts/checkpoints/stage1/hopper-medium-v2/stage1_seed0_replay.pt \
    --env-id hopper-medium-v2 \
    --train-steps 200000 \
    --experiment-name diffusion_pretrain_hopper
```

To ablate Stage 1, pass `--init-world-model-checkpoint` (a Stage 0 checkpoint) instead of
`--stage1-world-model-checkpoint`. There is no Stage 1 replay buffer in this path, so fall back to
`--dataset-path`:

```bash
python scripts/pretrain_diffusion.py \
    --init-world-model-checkpoint artifacts/checkpoints/stage0/hopper-medium-v2/wm_meanflow_seed0.pt \
    --dataset-path data/hopper-medium-v2.pt \
    --env-id hopper-medium-v2 \
    --train-steps 200000 \
    --experiment-name diffusion_pretrain_from_stage0_hopper
```

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--stage1-world-model-checkpoint` | one of these two | — | Stage 1 checkpoint (`.pt`) |
| `--init-world-model-checkpoint` | one of these two | — | Stage 0 checkpoint (`.pt`); ablates Stage 1 |
| `--stage1-replay-path` | one of these two | — | Stage 1's saved replay buffer (preferred replay bootstrap). Mutually exclusive with `--dataset-path` |
| `--dataset-path` | one of these two | — | Offline dataset; cold-start replay bootstrap for the Stage-1-ablation path only. Mutually exclusive with `--stage1-replay-path` |
| `--dataset-id` | no | `""` | |
| `--env-id` | no | `""` | |
| `--experiment-name` | no | `"experiment"` | |
| `--seed` | no | `0` | |
| `--context-length` | no | `8` | Must match Stage 1 |
| `--prediction-horizon` | no | `4` | Must match Stage 1 |
| `--hidden-dim` | no | `512` | Must match Stage 1 |
| `--depth` | no | `4` | |
| `--num-heads` | no | `8` | |
| `--batch-size` | no | `256` | |
| `--train-steps` | no | `1000` | |
| `--learning-rate` | no | `1e-4` | |
| `--flow-matching-type` | no | `"linear"` | Flow schedule (`"linear"` or `"cosine"`) |
| `--checkpoint-every` | no | `25000` | Save a resume checkpoint every N steps (0 = off) |
| `--resume-from-checkpoint` | no | — | Continue training from a mid-run or final diffusion pretrain checkpoint. `--train-steps` is the total, so it must exceed the steps already completed. Pass the same model, data-source and `--learning-rate` flags as for the original run |
| `--device` | no | `"cuda"` | |

---

### 6. Stage 2 FPO — `train_stage2.py`

Online fine-tuning of the flow policy inside the world model using Flow Policy Optimisation (FPO).
Like Stage 1, training interleaves real-environment collection with imagination-based training
every step, so the world model's dynamics adapter keeps fine-tuning on fresh transitions; the only
differences from Stage 1 are that a diffusion/flow-matching policy is used instead of a Gaussian
policy, and the context encoder is frozen by default (see `--context-encoder-lr-scale` below).
The world model comes from either a Stage 1 checkpoint
(normal pipeline) or a Stage 0 checkpoint (ablates Stage 1) — pair a Stage-0-sourced world model with
a diffusion pretrain checkpoint that was itself built from that same Stage 0 checkpoint.

The replay buffer used to bootstrap and continue online collection is sourced from
`--stage1-replay-path` (preferred: continues Stage 1's own saved buffer) or `--dataset-path`
(offline fallback, only for the Stage-1-ablation cold start where there is no Stage 1 buffer to
inherit) — exactly one of the two must be given.

`--diffusion-pretrain-checkpoint` is optional. Pass it to warm-start the flow policy from a
BC-pretrained checkpoint (DPPO-style). Omit it to start Stage 2 from a freshly random-initialized
flow policy (FPO-style — the FPO paper trains purely online, with no offline pretraining), for an
ablation comparing the two.

```bash
python scripts/train_stage2.py \
    --stage1-world-model-checkpoint artifacts/checkpoints/stage1/hopper-medium-v2/stage1_seed0.pt \
    --diffusion-pretrain-checkpoint artifacts/checkpoints/diffusion_pretrain/hopper-medium-v2/dp_seed0.pt \
    --stage1-replay-path artifacts/checkpoints/stage1/hopper-medium-v2/stage1_seed0_replay.pt \
    --env-id hopper-medium-v2 \
    --train-steps 500000 \
    --experiment-name stage2_fpo_hopper
```

To ablate Stage 1, pass `--stage0-world-model-checkpoint` instead of `--stage1-world-model-checkpoint`.
There is no Stage 1 replay buffer in this path, so fall back to `--dataset-path`:

```bash
python scripts/train_stage2.py \
    --stage0-world-model-checkpoint artifacts/checkpoints/stage0/hopper-medium-v2/wm_meanflow_seed0.pt \
    --diffusion-pretrain-checkpoint artifacts/checkpoints/diffusion_pretrain/hopper-medium-v2/policy_fm_from-stage0=wm_meanflow_seed0_seed0.pt \
    --dataset-path data/hopper-medium-v2.pt \
    --env-id hopper-medium-v2 \
    --train-steps 500000 \
    --experiment-name stage2_fpo_from_stage0_hopper
```

To ablate BC pretraining instead, omit `--diffusion-pretrain-checkpoint` and Stage 2 starts from a
random-initialized flow policy:

```bash
python scripts/train_stage2.py \
    --stage1-world-model-checkpoint artifacts/checkpoints/stage1/hopper-medium-v2/stage1_seed0.pt \
    --stage1-replay-path artifacts/checkpoints/stage1/hopper-medium-v2/stage1_seed0_replay.pt \
    --env-id hopper-medium-v2 \
    --train-steps 500000 \
    --experiment-name stage2_fpo_random_init_hopper
```

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--stage1-world-model-checkpoint` | one of these two | — | Stage 1 checkpoint |
| `--stage0-world-model-checkpoint` | one of these two | — | Stage 0 checkpoint; ablates Stage 1 |
| `--diffusion-pretrain-checkpoint` | no | — | Diffusion pretrain checkpoint; omit for a random-initialized flow policy (FPO-style, ablates BC pretraining) |
| `--stage1-replay-path` | one of these two | — | Stage 1's saved replay buffer (preferred replay bootstrap — continues online collection). Mutually exclusive with `--dataset-path` |
| `--dataset-path` | one of these two | — | Offline dataset; cold-start replay bootstrap for the Stage-1-ablation path only. Mutually exclusive with `--stage1-replay-path` |
| `--resume-from-checkpoint` | no | — | Continue training from a mid-run or final Stage 2 checkpoint; its `_replay.pt` file must be in the same folder. Skips warmup. `--train-steps` is the total, so it must exceed the steps already completed. Pass the world-model and replay-source flags as for the original run |
| `--dataset-id` | no | `""` | |
| `--env-id` | no | `""` | |
| `--experiment-name` | no | `"experiment"` | |
| `--seed` | no | `0` | |
| `--context-length` | no | `8` | |
| `--prediction-horizon` | no | `4` | |
| `--hidden-dim` | no | `512` | |
| `--policy-depth` | no | `4` | Diffusion policy transformer depth (separate from the WM encoder/adapter) |
| `--policy-num-heads` | no | `8` | Diffusion policy attention heads |
| `--batch-size` | no | `64` | |
| `--train-steps` | no | `1000` | |
| `--world-model-learning-rate` | no | `3e-4` | |
| `--context-encoder-lr-scale` | no | `0.0` | Context-encoder training ablation. `0.0` keeps the encoder frozen after Stage 1 (default, matches the stationary-conditioning hypothesis). A value `> 0.0` trains the encoder jointly with the dynamics adapter at `world_model_learning_rate * this scale`, mirroring Stage 1's `--context-encoder-lr-scale` |
| `--policy-learning-rate` | no | `3e-4` | |
| `--value-learning-rate` | no | `3e-4` | |
| `--imagination-horizon` | no | `16` | |
| `--imagination-batch-size` | no | `64` | |
| `--imagination-sampling-schedule` | no | `1.0 0.25 0.0` | Mean-flow denoising schedule for WM transitions during imagination (directly-specified, not derived from a step count) |
| `--num-policy-flow-steps` | no | `8` | ODE steps for policy rollout |
| `--reward-loss-weight` | no | `1.0` | |
| `--lambda-return` | no | `0.95` | |
| `--fpo-samples` | no | `8` | Number of action samples for FPO gradient estimate |
| `--fpo-clipping-epsilon` | no | `0.05` | FPO importance-weight clipping |
| `--env-chunks-per-train-step` | no | `1` | Diffusion-policy action chunks (each `replan_steps` long) collected from the real env per training step. Online collection is always on, mirroring Stage 1's `--env-steps-per-train-step`; this only controls the cadence |
| `--deterministic-collection` | no | flag | |
| `--device` | no | `"cuda"` | |
| `--artifact-root` | no | `"artifacts"` | |
| `--output-root` | no | `"runs"` | |

Note: at training time the context encoder, dynamics adapter, and diffusion policy are all loaded from `--stage1-world-model-checkpoint`/`--diffusion-pretrain-checkpoint`, not built fresh from `Stage2Config`. `--context-length`, `--prediction-horizon`, `--hidden-dim`, `--policy-depth`, and `--policy-num-heads` only matter as metadata recorded on the saved Stage 2 checkpoint (used when that checkpoint is later reloaded); they should match the architecture actually baked into the input checkpoints, not be used to change it.

Note: online collection always runs against a real `--env-id` (auto-created via `gymnasium.make`), exactly like Stage 1 — Stage 2 is not just imagination replay, it keeps collecting and fine-tuning the dynamics adapter throughout training.

---

### 7. Stage 2 DSRL — `train_stage2_dsrl.py`

SAC noise actor trained over frozen world-model context + frozen flow policy (DSRL in imagination).

```bash
python scripts/train_stage2_dsrl.py \
    --env-id Walker2d-v4 \
    --stage1-checkpoint artifacts/checkpoints/stage1/walker2d/stage1_seed0.pt \
    --diffusion-pretrain-checkpoint artifacts/checkpoints/diffusion_pretrain/walker2d/dp_seed0.pt \
    --train-steps 100000 \
    --warmup-steps 1000 \
    --experiment-name stage2_dsrl_walker
```

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--env-id` | yes | — | Gymnasium environment ID |
| `--stage1-checkpoint` | yes | — | Stage 1 world model checkpoint |
| `--diffusion-pretrain-checkpoint` | yes | — | Diffusion pretrain checkpoint |
| `--experiment-name` | no | `"experiment"` | |
| `--dataset-id` | no | `""` | |
| `--seed` | no | `0` | |
| `--actor-hidden-dim` | no | `256` | SAC actor MLP hidden size |
| `--actor-num-layers` | no | `3` | SAC actor MLP depth |
| `--critic-hidden-dim` | no | `256` | Twin-critic MLP hidden size |
| `--critic-num-layers` | no | `3` | |
| `--action-magnitude` | no | `1.5` | Tanh squashing scale for noise output |
| `--actor-lr` | no | `3e-4` | |
| `--critic-lr` | no | `3e-4` | |
| `--alpha-lr` | no | `3e-4` | Entropy temperature learning rate |
| `--tau` | no | `0.005` | Soft target update rate |
| `--gamma` | no | `0.99` | Discount factor (effective: `gamma^action_horizon`) |
| `--action-horizon` | no | `4` | Number of steps per action chunk |
| `--num-policy-flow-steps` | no | `8` | ODE steps for flow policy |
| `--replay-buffer-capacity` | no | `100000` | |
| `--batch-size` | no | `256` | |
| `--warmup-steps` | no | `1000` | Transitions collected with random actor before training |
| `--train-steps` | no | `100000` | |
| `--collect-every` | no | `1` | Collect a real episode every N training steps |
| `--log-every` | no | `1000` | |
| `--save-every` | no | `10000` | |
| `--device` | no | `"cuda"` | |
| `--artifact-root` | no | `"artifacts"` | |
| `--output-root` | no | `"runs"` | |

---

## Baselines

The baseline methods skip the world model and train directly on the real environment.

### Baseline FPO — `train_baseline_fpo.py`

```bash
python scripts/train_baseline_fpo.py \
    --env-id Walker2d-v4 \
    --dataset-path data/walker2d-medium.pt \
    --train-steps 100000 \
    --experiment-name baseline_fpo_walker
```

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--env-id` | yes | — | |
| `--dataset-path` | yes | — | Used to fit observation normalisation stats |
| `--experiment-name` | no | `"experiment"` | |
| `--dataset-id` | no | dataset filename stem | |
| `--seed` | no | `0` | |
| `--hidden-dim` | no | `512` | |
| `--depth` | no | `4` | |
| `--num-heads` | no | `8` | |
| `--train-steps` | no | `1000` | |
| `--policy-learning-rate` | no | `1e-4` | |
| `--value-learning-rate` | no | `1e-4` | |
| `--action-horizon` | no | `4` | |
| `--fpo-samples` | no | `8` | |
| `--fpo-clipping-epsilon` | no | `0.05` | |
| `--num-policy-flow-steps` | no | `8` | |
| `--episodes-per-step` | no | `4` | Real episodes collected per training step |
| `--gamma` | no | `0.99` | |
| `--device` | no | `"cuda"` | |
| `--artifact-root` | no | `"artifacts"` | |
| `--output-root` | no | `"runs"` | |

---

### Baseline DSRL — `train_baseline_dsrl.py`

SAC noise actor + frozen flow policy trained directly on the real environment (no world model).

```bash
python scripts/train_baseline_dsrl.py \
    --env-id Walker2d-v4 \
    --dataset-path data/walker2d-medium.pt \
    --train-steps 100000 \
    --warmup-steps 1000 \
    --experiment-name baseline_dsrl_walker
```

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--env-id` | yes | — | |
| `--dataset-path` | yes | — | Used to fit normalisation stats |
| `--experiment-name` | no | `"experiment"` | |
| `--dataset-id` | no | dataset filename stem | |
| `--seed` | no | `0` | |
| `--policy-hidden-dim` | no | `512` | Frozen flow policy hidden size |
| `--policy-depth` | no | `4` | |
| `--policy-num-heads` | no | `8` | |
| `--actor-hidden-dim` | no | `256` | SAC actor MLP hidden size |
| `--actor-num-layers` | no | `3` | |
| `--critic-hidden-dim` | no | `256` | |
| `--critic-num-layers` | no | `3` | |
| `--action-magnitude` | no | `1.5` | |
| `--actor-lr` | no | `3e-4` | |
| `--critic-lr` | no | `3e-4` | |
| `--alpha-lr` | no | `3e-4` | |
| `--tau` | no | `0.005` | |
| `--gamma` | no | `0.99` | |
| `--action-horizon` | no | `4` | |
| `--num-policy-flow-steps` | no | `8` | |
| `--replay-buffer-capacity` | no | `100000` | |
| `--batch-size` | no | `256` | |
| `--warmup-steps` | no | `1000` | |
| `--train-steps` | no | `100000` | |
| `--collect-every` | no | `1` | |
| `--log-every` | no | `1000` | |
| `--save-every` | no | `10000` | |
| `--device` | no | `"cuda"` | |
| `--artifact-root` | no | `"artifacts"` | |
| `--output-root` | no | `"runs"` | |

---

## Other Scripts

These scripts don't have full flag tables here — run them with `--help` for the current flag list.

- **`train_gaussian_direct.py`** — Diagnostic: standard on-policy PPO on a Gaussian policy, real environment only, no world model. Used to isolate whether Stage 1 instability comes from the world model or the actor-critic itself. Config: `GaussianDirectPGConfig`.
- **`train_gaussian_sac.py`** — Diagnostic: standard SAC on a Gaussian policy, real environment only, no world model. Config: `GaussianSACConfig`.
- **`train_sb3_sac.py`** — Runs Stable-Baselines3's SAC on Hopper as an external reference point for the from-scratch SAC implementations above.
- **`render_episode.py`** — Renders the best episode from a DiPA-WM `.pt` dataset to an MP4 for visual sanity-checking. Requires `--dataset-path` and `--env-id`.
- **`benchmark_speed.py`** — Benchmarks individual components of the Stage 1 training loop (forward/backward pass timing, imagination rollout cost, etc.).
- **`train_baseline_dppo.py`** — Not implemented yet; calling it raises `NotImplementedError`.

---

## Evaluation — `eval_policy.py`

Evaluates any saved checkpoint. The checkpoint type determines which model is loaded and how rollouts are collected.

```bash
# Stage 1 (Gaussian actor)
python scripts/eval_policy.py \
    artifacts/checkpoints/stage1/hopper-medium-v2/stage1_seed0.pt \
    --checkpoint_type stage1 \
    --env_id hopper-medium-v2 \
    --num_episodes 20

# Diffusion pretrain (frozen context + flow policy)
python scripts/eval_policy.py \
    artifacts/checkpoints/diffusion_pretrain/hopper-medium-v2/dp_seed0.pt \
    --checkpoint_type diffusion_pretrain \
    --env_id hopper-medium-v2

# Stage 2 FPO
python scripts/eval_policy.py \
    artifacts/checkpoints/stage2_fpo/hopper-medium-v2/stage2_seed0.pt \
    --checkpoint_type stage2_fpo \
    --env_id hopper-medium-v2

# Baseline DSRL
python scripts/eval_policy.py \
    artifacts/checkpoints/baseline_dsrl/walker2d/baseline_dsrl_seed0.pt \
    --checkpoint_type baseline_dsrl \
    --env_id Walker2d-v4

# Stage 2 DSRL
python scripts/eval_policy.py \
    artifacts/checkpoints/stage2_dsrl/walker2d/stage2_dsrl_seed0.pt \
    --checkpoint_type stage2_dsrl \
    --env_id Walker2d-v4 \
    --deterministic
```

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `checkpoint` | yes (positional) | — | Path to the checkpoint `.pt` file |
| `--checkpoint_type` | yes | — | One of `stage1`, `diffusion_pretrain`, `stage2_fpo`, `baseline_dsrl`, `stage2_dsrl` |
| `--env_id` | yes | — | Gymnasium environment ID |
| `--num_episodes` | no | `10` | Number of evaluation episodes |
| `--seed` | no | `0` | Seed offset for episode seeds |
| `--device` | no | `"cuda"` | |
| `--deterministic` | no | flag | Use deterministic actor (tanh(mean) noise, no sampling) |
| `--max_steps` | no | `None` | Truncate episodes after this many environment steps |
| `--num_policy_flow_steps` | no | `8` | ODE integration steps for flow policy |
| `--stage1_checkpoint` | no | `None` | Override Stage 1 path for `diffusion_pretrain` type when the path stored in the config is no longer valid |
| `--output` | no | `None` | Save eval results as JSON to this path |

The same evaluation is available from Python as `run_policy_eval(EvalConfig(...), env=None)` in `dipawm.eval`. A passed `env` is used and left open.
