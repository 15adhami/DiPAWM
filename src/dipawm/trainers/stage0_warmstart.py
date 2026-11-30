from __future__ import annotations

import dataclasses
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from dipawm.config import Stage0GaussianWarmstartConfig
from dipawm.data import EpisodeReplayBuffer, build_history_window, load_offline_episodes
from dipawm.data.schemas import ContextEncoding, PolicyCondition
from dipawm.models.policy import GaussianPolicy
from dipawm.models.value import ValueModel
from dipawm.envs import GymEnv, make_gym_env
from dipawm.rollout import collect_gaussian_policy_episode
from dipawm.utils import CheckpointManifest, create_adamw, load_stage0_checkpoint, maybe_compile, resolve_device, seed_everything, utc_timestamp


def run_stage0_warmstart(config: Stage0GaussianWarmstartConfig, env: GymEnv | None = None) -> None:
    """Behaviour-clone a GaussianPolicy and pre-train a ValueModel on offline data.

    Both models use a frozen Stage 0 context encoder so their representations are
    already aligned with Stage 1.  The saved checkpoint is compatible with
    Stage1Config.init_gaussian_policy_checkpoint and is loaded via
    load_stage0_gaussian_policy_checkpoint(path, obs_dim, hidden_dim, act_dim).

    The final evaluation runs on `env`, which stays open. Without `env`, it runs on a
    new env made from config.env_id, and is skipped if env_id is empty.
    """
    if config.dataset_path is None:
        raise ValueError("Stage0GaussianWarmstartConfig requires dataset_path.")
    if config.init_world_model_checkpoint is None:
        raise ValueError("Stage0GaussianWarmstartConfig requires init_world_model_checkpoint.")

    seed_everything(config.seed)
    device = resolve_device(config.device)

    episodes = load_offline_episodes(config.dataset_path)
    if not episodes:
        raise ValueError("Offline dataset is empty.")
    obs_dim = episodes[0].states.shape[-1]
    act_dim = episodes[0].actions.shape[-1]

    context_encoder, _, normalization, stage0_config = load_stage0_checkpoint(
        checkpoint_path=config.init_world_model_checkpoint,
        obs_dim=obs_dim,
        act_dim=act_dim,
    )
    context_encoder = context_encoder.to(device).eval()
    for p in context_encoder.parameters():
        p.requires_grad_(False)
    context_encoder = maybe_compile(context_encoder)
    normalization = normalization.to(device)

    # Use context_length and hidden_dim from the stage0 checkpoint so dimensions match.
    # The config is updated so the saved checkpoint records the values actually used.
    config = dataclasses.replace(
        config, context_length=stage0_config.context_length, hidden_dim=stage0_config.hidden_dim
    )
    context_length = config.context_length
    hidden_dim = config.hidden_dim

    bc_replay = EpisodeReplayBuffer(context_length=context_length, prediction_horizon=1)
    for episode in episodes:
        bc_replay.add_episode(
            states=episode.states,
            actions=episode.actions,
            rewards=episode.rewards,
            dones=episode.dones,
        )
    # Do NOT delete episodes yet — needed for MC return value cache below.

    # ------------------------------------------------------------------
    # Pre-compute BC cache
    # ------------------------------------------------------------------
    # The context encoder is frozen and the offline dataset is fixed, so
    # there is no reason to re-run it every training step.
    # Cap at 100k examples to bound memory (~200 MB for 512-dim pooled vectors).
    print("Pre-computing BC context cache...")
    n_cache = min(100_000, config.train_steps * config.batch_size)
    precompute_batch = 2048
    all_pooled: list[torch.Tensor] = []
    all_states: list[torch.Tensor] = []
    all_actions: list[torch.Tensor] = []
    with torch.no_grad():
        collected = 0
        while collected < n_cache:
            bs = min(precompute_batch, n_cache - collected)
            window = bc_replay.sample_window(batch_size=bs)
            norm_history = normalization.normalize_obs(window.history_states.to(device))
            history_actions = window.history_actions.to(device)
            history_action_mask = window.history_action_mask.to(device)
            norm_current_state = normalization.normalize_obs(window.current_state.to(device))
            target_action = window.future_actions[:, 0, :].to(device)
            ctx = context_encoder(norm_history, history_actions, history_action_mask=history_action_mask)
            all_pooled.append(ctx.pooled.cpu())
            all_states.append(norm_current_state.cpu())
            all_actions.append(target_action.cpu())
            collected += bs
    cache_pooled = torch.cat(all_pooled, dim=0)
    cache_states = torch.cat(all_states, dim=0)
    cache_actions = torch.cat(all_actions, dim=0)
    n_cache = cache_pooled.shape[0]
    print(f"  Cached {n_cache} BC examples.")
    del all_pooled, all_states, all_actions

    # ------------------------------------------------------------------
    # Pre-compute value cache (full Monte Carlo returns from offline data)
    # ------------------------------------------------------------------
    # G_t = sum_{k=t}^{T-1} discount^(k-t) * r_k  — the true discounted
    # return from each state to the end of its episode.  This is the correct
    # fixed-point target for the value function: V*(s) = E[G_t | s_t = s].
    # Using partial H-step returns underestimates the target by a factor of
    # ~(1/(1-discount)) / H which completely mismatches Stage 1's lambda
    # returns that include a value bootstrap.
    val_cache_pooled: torch.Tensor | None = None
    val_cache_states: torch.Tensor | None = None
    val_cache_returns: torch.Tensor | None = None

    if config.value_train_steps > 0:
        print("Pre-computing value training cache (full Monte Carlo returns)...")

        # Step 1: backward scan over every episode to get G_t for each timestep.
        episode_mc_returns: list[torch.Tensor] = []
        for episode in episodes:
            rewards = episode.rewards.squeeze(-1)  # [T]
            T = rewards.shape[0]
            mc = torch.zeros(T)
            G = 0.0
            for t in reversed(range(T)):
                G = rewards[t].item() + config.value_discount * G
                mc[t] = G
            episode_mc_returns.append(mc)

        total_transitions = sum(mc.shape[0] for mc in episode_mc_returns)
        n_val_cache = min(100_000, config.value_train_steps * config.batch_size)

        # Step 2: randomly sample (episode, timestep) pairs from the flat index.
        # Use an isolated generator so MC sampling doesn't shift the global RNG
        # state that the BC training loop depends on for mini-batch ordering.
        _mc_gen = torch.Generator()
        _mc_gen.manual_seed(config.seed + 1)
        perm = torch.randperm(total_transitions, generator=_mc_gen)[:n_val_cache]
        ep_sizes = torch.tensor([mc.shape[0] for mc in episode_mc_returns], dtype=torch.long)
        cum = torch.cat([torch.zeros(1, dtype=torch.long), ep_sizes.cumsum(0)])
        # bucketize: for flat index i, ep_for_flat[i] is the episode, t_for_flat[i] is the step.
        ep_for_flat = torch.bucketize(perm, cum[1:], right=True)
        t_for_flat = perm - cum[ep_for_flat]

        # Step 3: encode contexts in batches.
        all_val_pooled: list[torch.Tensor] = []
        all_val_states: list[torch.Tensor] = []
        all_val_returns: list[torch.Tensor] = []
        with torch.no_grad():
            for batch_start in range(0, n_val_cache, precompute_batch):
                batch_ep = ep_for_flat[batch_start:batch_start + precompute_batch]
                batch_t = t_for_flat[batch_start:batch_start + precompute_batch]
                bs = len(batch_ep)

                hist_states_b = torch.zeros(bs, context_length, obs_dim)
                hist_actions_b = torch.zeros(bs, context_length, act_dim)
                hist_mask_b = torch.zeros(bs, context_length, dtype=torch.bool)
                cur_states_b = torch.zeros(bs, obs_dim)
                returns_b = torch.zeros(bs, 1)

                for i in range(bs):
                    ep_idx = batch_ep[i].item()
                    t = batch_t[i].item()
                    ep = episodes[ep_idx]
                    hist_states_b[i], hist_actions_b[i], hist_mask_b[i] = build_history_window(
                        states=ep.states[:t + 1],
                        actions=ep.actions[:t],
                        context_length=context_length,
                        act_dim=act_dim,
                    )
                    cur_states_b[i] = ep.states[t]
                    returns_b[i, 0] = episode_mc_returns[ep_idx][t]

                norm_hist = normalization.normalize_obs(hist_states_b.to(device))
                norm_cur = normalization.normalize_obs(cur_states_b.to(device))
                ctx = context_encoder(
                    norm_hist, hist_actions_b.to(device),
                    history_action_mask=hist_mask_b.to(device),
                )
                all_val_pooled.append(ctx.pooled.cpu())
                all_val_states.append(norm_cur.cpu())
                all_val_returns.append(returns_b)

        val_cache_pooled = torch.cat(all_val_pooled, dim=0)
        val_cache_states = torch.cat(all_val_states, dim=0)
        val_cache_returns = torch.cat(all_val_returns, dim=0)
        n_val_cache = val_cache_pooled.shape[0]
        ret_min = val_cache_returns.min().item()
        ret_max = val_cache_returns.max().item()
        print(f"  Cached {n_val_cache} value training examples. "
              f"MC return range: [{ret_min:.1f}, {ret_max:.1f}]")
        del all_val_pooled, all_val_states, all_val_returns, episode_mc_returns

    del episodes

    # ------------------------------------------------------------------
    # BC policy training
    # ------------------------------------------------------------------
    # Re-seed before BC training so that policy initialization and mini-batch
    # ordering are identical whether or not value-cache precomputation ran above.
    # The value-cache GPU forward passes shift the global RNG state despite the
    # isolated MC-sampling generator, causing a 2× BC quality regression without this.
    seed_everything(config.seed)
    gaussian_policy = GaussianPolicy(
        obs_dim=obs_dim, hidden_dim=hidden_dim, act_dim=act_dim,
        log_std_min=config.policy_log_std_min, log_std_max=config.policy_log_std_max,
    ).to(device)
    gaussian_policy = maybe_compile(gaussian_policy)
    optimizer = create_adamw(gaussian_policy.parameters(), lr=config.learning_rate)

    log_dir = config.output_root / config.experiment_name / f"seed{config.seed}"
    writer = SummaryWriter(log_dir=str(log_dir))
    last_loss = float("nan")
    try:
        for step in range(config.train_steps):
            gaussian_policy.train()
            idx = torch.randint(0, n_cache, (config.batch_size,))
            pooled = cache_pooled[idx].to(device)
            current_state = cache_states[idx].to(device)
            target_action = cache_actions[idx].to(device)

            # Reconstruct a minimal ContextEncoding — GaussianPolicy only reads .pooled
            context = ContextEncoding(tokens=pooled.unsqueeze(1), pooled=pooled)
            condition = PolicyCondition(context=context, current_state=current_state)
            dist = gaussian_policy.distribution(condition)
            loss = -dist.log_prob(target_action).sum(-1).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gaussian_policy.parameters(), max_norm=1.0)
            optimizer.step()

            last_loss = loss.item()
            if (step + 1) % config.log_every == 0 or step == 0:
                print(f"step={step + 1}/{config.train_steps}  bc_nll={last_loss:.4f}")
                writer.add_scalar("train/bc_nll", last_loss, step + 1)

            if config.save_every > 0 and (step + 1) % config.save_every == 0:
                _save_warmstart_checkpoint(config, gaussian_policy, None, obs_dim, act_dim, hidden_dim, step, last_loss)
    finally:
        writer.close()

    # ------------------------------------------------------------------
    # Value model pre-training on partial offline returns
    # ------------------------------------------------------------------
    value_model: ValueModel | None = None
    last_value_loss = float("nan")

    if config.value_train_steps > 0 and val_cache_pooled is not None:
        print(f"Pre-training value model for {config.value_train_steps} steps...")
        value_model = ValueModel(obs_dim=obs_dim, hidden_dim=hidden_dim, num_bins=config.value_num_bins).to(device)
        value_model = maybe_compile(value_model)
        value_optimizer = create_adamw(value_model.parameters(), lr=config.value_learning_rate)
        n_val = val_cache_pooled.shape[0]
        for step in range(config.value_train_steps):
            value_model.train()
            idx = torch.randint(0, n_val, (config.batch_size,))
            pooled = val_cache_pooled[idx].to(device)
            current_state = val_cache_states[idx].to(device)
            targets = val_cache_returns[idx].to(device)

            context = ContextEncoding(tokens=pooled.unsqueeze(1), pooled=pooled)
            condition = PolicyCondition(context=context, current_state=current_state)
            value_loss = value_model.loss(condition, targets)

            value_optimizer.zero_grad(set_to_none=True)
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(value_model.parameters(), max_norm=1.0)
            value_optimizer.step()

            last_value_loss = value_loss.item()
            if (step + 1) % config.log_every == 0 or step == 0:
                print(f"  value step={step + 1}/{config.value_train_steps}  value_mse={last_value_loss:.4f}")
        print(f"Value pre-training complete. Final MSE={last_value_loss:.4f}")

    # Saved before evaluating, so a failed evaluation keeps the trained models.
    _save_warmstart_checkpoint(
        config, gaussian_policy, value_model, obs_dim, act_dim, hidden_dim,
        config.train_steps - 1, last_loss, value_loss=last_value_loss,
    )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    if config.eval_episodes > 0 and (env is not None or config.env_id):
        print(f"Evaluating over {config.eval_episodes} episodes in {config.env_id or 'the passed env'}...")
        owned_env = env is None
        if env is None:
            env = make_gym_env(config.env_id)
        gaussian_policy.eval()
        returns = []
        for i in range(config.eval_episodes):
            ep = collect_gaussian_policy_episode(
                env=env,
                context_encoder=context_encoder,
                gaussian_policy=gaussian_policy,
                normalization=normalization,
                context_length=context_length,
                device=device,
                seed=config.seed + i,
                deterministic=True,
            )
            ep_return = float(ep.rewards.sum())
            returns.append(ep_return)
            print(
                f"  ep {i:2d}: return={ep_return:8.2f}  steps={len(ep.rewards):4d}"
                f"  action_mean={ep.actions.mean():+.3f}"
                f"  action_std={ep.actions.std():.3f}"
                f"  action_min={ep.actions.min():+.3f}"
                f"  action_max={ep.actions.max():+.3f}"
            )
        if owned_env:
            env.close()
        mean_eval_return = sum(returns) / len(returns)
        print(f"  mean_eval_return={mean_eval_return:.2f}  (min={min(returns):.2f}  max={max(returns):.2f})")
        # Saved again to record the evaluation score.
        _save_warmstart_checkpoint(
            config, gaussian_policy, value_model, obs_dim, act_dim, hidden_dim,
            config.train_steps - 1, last_loss, mean_eval_return, last_value_loss,
        )

    print("Gaussian policy warmstart complete.")


def _save_warmstart_checkpoint(
    config: Stage0GaussianWarmstartConfig,
    policy: GaussianPolicy,
    value_model: ValueModel | None,
    obs_dim: int,
    act_dim: int,
    hidden_dim: int,
    step: int,
    loss: float,
    mean_eval_return: float | None = None,
    value_loss: float | None = None,
) -> None:
    dataset_tag = config.dataset_id or config.env_id
    artifact_dir = config.artifact_root / "checkpoints" / "stage0" / dataset_tag
    artifact_dir.mkdir(parents=True, exist_ok=True)

    artifact_id = f"gaussian_bc_seed{config.seed}"
    checkpoint_path = artifact_dir / f"{artifact_id}.pt"
    manifest_path = artifact_dir / f"{artifact_id}.json"

    payload: dict = {"config": config, "gaussian_policy": policy.state_dict()}
    if value_model is not None:
        payload["value_model"] = value_model.state_dict()

    torch.save(payload, checkpoint_path)

    metrics: dict = {"bc_nll": loss, "step": step}
    if mean_eval_return is not None:
        metrics["mean_eval_return"] = mean_eval_return
    if value_loss is not None:
        metrics["value_pretrain_mse"] = value_loss

    manifest = CheckpointManifest(
        stage="stage0_warmstart",
        artifact_type="gaussian_policy",
        artifact_id=artifact_id,
        seed=config.seed,
        created_at=utc_timestamp(),
        env_id=config.env_id,
        dataset_id=config.dataset_id,
        model_family="gaussian_bc",
        hidden_dim=hidden_dim,
        metrics_summary=metrics,
    )
    manifest.to_json(manifest_path)
    print(f"  Saved warmstart checkpoint -> {checkpoint_path}")
