from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from dipawm.config import EvalConfig
from dipawm.data.replay import Episode
from dipawm.envs import GymEnv, make_gym_env
from dipawm.eval.runner import print_eval_summary, run_eval_episodes, save_eval_result
from dipawm.rollout import collect_diffusion_policy_episode, collect_gaussian_policy_episode
from dipawm.utils import resolve_device
from dipawm.utils.artifacts import (
    load_baseline_dsrl_checkpoint,
    load_diffusion_pretrain_checkpoint,
    load_gaussian_policy_from_stage1_checkpoint,
    load_stage1_checkpoint,
    load_stage2_dsrl_checkpoint,
    load_stage2_fpo_checkpoint,
)

EVAL_CHECKPOINT_TYPES = ("stage1", "diffusion_pretrain", "stage2_fpo", "baseline_dsrl", "stage2_dsrl")


def run_policy_eval(config: EvalConfig, env: GymEnv | None = None) -> None:
    """Evaluate the checkpoint in `config` over real environment episodes.

    A passed `env` is used and left open; config.env_id then only labels the results.
    """
    if config.checkpoint is None:
        raise ValueError("EvalConfig requires checkpoint.")
    if config.checkpoint_type not in EVAL_CHECKPOINT_TYPES:
        raise ValueError(
            f"Unknown checkpoint_type {config.checkpoint_type!r}; expected one of {', '.join(EVAL_CHECKPOINT_TYPES)}."
        )
    if env is None and not config.env_id:
        raise ValueError("EvalConfig requires env_id when no env is passed.")

    device = resolve_device(config.device)
    checkpoint_path = Path(config.checkpoint)

    owned_env = env is None
    if env is None:
        env = make_gym_env(config.env_id)
    try:
        obs_dim = env.spec.obs_dim
        act_dim = env.spec.act_dim

        if config.checkpoint_type == "stage1":
            context_encoder, _, normalization, trained_config = load_stage1_checkpoint(
                checkpoint_path, obs_dim=obs_dim, act_dim=act_dim
            )
            gaussian_policy = load_gaussian_policy_from_stage1_checkpoint(
                checkpoint_path, obs_dim=obs_dim, act_dim=act_dim
            )
            context_encoder = context_encoder.to(device).eval()
            gaussian_policy = gaussian_policy.to(device).eval()

            def collect_fn(seed: int) -> Episode:
                return collect_gaussian_policy_episode(
                    env=env,
                    context_encoder=context_encoder,
                    gaussian_policy=gaussian_policy,
                    normalization=normalization,
                    context_length=trained_config.context_length,
                    device=device,
                    seed=seed,
                    deterministic=config.deterministic,
                    max_steps=config.max_steps,
                )

        elif config.checkpoint_type == "diffusion_pretrain":
            diffusion_policy, pretrain_config = load_diffusion_pretrain_checkpoint(
                checkpoint_path, obs_dim=obs_dim, act_dim=act_dim
            )
            stage1_path = (
                config.stage1_checkpoint
                if config.stage1_checkpoint
                else pretrain_config.stage1_world_model_checkpoint
            )
            if stage1_path is None or not Path(stage1_path).exists():
                raise ValueError(
                    "Cannot locate Stage 1 world-model checkpoint. "
                    "Set stage1_checkpoint or ensure the path in the pretrain config is still valid."
                )
            context_encoder, _, normalization, stage1_config = load_stage1_checkpoint(
                stage1_path, obs_dim=obs_dim, act_dim=act_dim
            )
            context_encoder = context_encoder.to(device).eval()
            diffusion_policy = diffusion_policy.to(device).eval()

            def collect_fn(seed: int) -> Episode:
                return collect_diffusion_policy_episode(
                    env=env,
                    context_encoder=context_encoder,
                    diffusion_policy=diffusion_policy,
                    normalization=normalization,
                    context_length=stage1_config.context_length,
                    action_horizon=pretrain_config.prediction_horizon,
                    num_policy_flow_steps=config.num_policy_flow_steps,
                    device=device,
                    seed=seed,
                    deterministic=config.deterministic,
                    max_steps=config.max_steps,
                )

        elif config.checkpoint_type == "stage2_fpo":
            context_encoder, _, diffusion_policy, _, normalization, trained_config = load_stage2_fpo_checkpoint(
                checkpoint_path, obs_dim=obs_dim, act_dim=act_dim
            )
            context_encoder = context_encoder.to(device).eval()
            diffusion_policy = diffusion_policy.to(device).eval()

            def collect_fn(seed: int) -> Episode:
                return collect_diffusion_policy_episode(
                    env=env,
                    context_encoder=context_encoder,
                    diffusion_policy=diffusion_policy,
                    normalization=normalization,
                    context_length=trained_config.context_length,
                    action_horizon=trained_config.chunk_size,
                    num_policy_flow_steps=config.num_policy_flow_steps,
                    device=device,
                    seed=seed,
                    deterministic=config.deterministic,
                    max_steps=config.max_steps,
                )

        elif config.checkpoint_type == "baseline_dsrl":
            actor, flow_policy, normalization, trained_config = load_baseline_dsrl_checkpoint(
                checkpoint_path, obs_dim=obs_dim, act_dim=act_dim
            )
            actor = actor.to(device).eval()
            flow_policy = flow_policy.to(device).eval()

            def collect_fn(seed: int) -> Episode:
                return _run_baseline_dsrl_episode(
                    env=env,
                    actor=actor,
                    flow_policy=flow_policy,
                    normalization=normalization,
                    action_horizon=trained_config.action_horizon,
                    num_policy_flow_steps=config.num_policy_flow_steps,
                    device=device,
                    seed=seed,
                    deterministic=config.deterministic,
                    max_steps=config.max_steps,
                )

        elif config.checkpoint_type == "stage2_dsrl":
            context_encoder, diffusion_policy, actor, _, normalization, trained_config = load_stage2_dsrl_checkpoint(
                checkpoint_path, obs_dim=obs_dim, act_dim=act_dim
            )
            # Re-load stage1 config to get context_length (not stored in Stage2DsrlConfig)
            _, _, _, stage1_config = load_stage1_checkpoint(
                trained_config.stage1_world_model_checkpoint, obs_dim=obs_dim, act_dim=act_dim
            )
            context_encoder = context_encoder.to(device).eval()
            diffusion_policy = diffusion_policy.to(device).eval()
            actor = actor.to(device).eval()

            def collect_fn(seed: int) -> Episode:
                return _run_stage2_dsrl_episode(
                    env=env,
                    context_encoder=context_encoder,
                    diffusion_policy=diffusion_policy,
                    actor=actor,
                    normalization=normalization,
                    context_length=stage1_config.context_length,
                    action_horizon=trained_config.action_horizon,
                    num_policy_flow_steps=config.num_policy_flow_steps,
                    device=device,
                    seed=seed,
                    deterministic=config.deterministic,
                    max_steps=config.max_steps,
                )

        result = run_eval_episodes(collect_fn=collect_fn, num_episodes=config.num_episodes, seed_offset=config.seed)
    finally:
        if owned_env:
            env.close()

    label = f"{config.checkpoint_type} | {config.env_id}"
    print_eval_summary(result, label=label)

    if config.output:
        save_eval_result(result, Path(config.output))
        print(f"Saved eval results to {config.output}")


@torch.no_grad()
def _run_baseline_dsrl_episode(
    env,
    actor,
    flow_policy,
    normalization,
    action_horizon: int,
    num_policy_flow_steps: int,
    device,
    seed: int | None,
    deterministic: bool,
    max_steps: int | None,
) -> Episode:
    obs, _ = env.reset(seed=seed)
    rewards: list[float] = []
    done = False

    while not done:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        norm_obs = normalization.normalize_obs(obs_t)

        if deterministic:
            mean, _ = actor(norm_obs)
            noise_flat = actor.action_magnitude * torch.tanh(mean)
        else:
            noise_flat, _ = actor.sample(norm_obs)

        initial_noise = noise_flat.reshape(1, action_horizon, env.spec.act_dim)
        action_chunk = flow_policy.sample_action_chunk_from_noise(
            current_state=norm_obs,
            initial_noise=initial_noise,
            num_steps=num_policy_flow_steps,
        )

        for step_action in action_chunk.squeeze(0):
            action = np.clip(step_action.cpu().numpy(), env.spec.action_low, env.spec.action_high)
            obs, reward, terminated, truncated, _ = env.step(action)
            rewards.append(float(reward))
            done = terminated or truncated
            if done or (max_steps is not None and len(rewards) >= max_steps):
                done = True
                break

    return Episode(
        states=torch.zeros(1),
        actions=torch.zeros(1),
        rewards=torch.tensor(rewards, dtype=torch.float32),
        dones=torch.zeros(len(rewards)),
    )


@torch.no_grad()
def _run_stage2_dsrl_episode(
    env,
    context_encoder,
    diffusion_policy,
    actor,
    normalization,
    context_length: int,
    action_horizon: int,
    num_policy_flow_steps: int,
    device,
    seed: int | None,
    deterministic: bool,
    max_steps: int | None,
) -> Episode:
    from dipawm.data.schemas import PolicyCondition
    from dipawm.data.history import build_history_window

    obs, _ = env.reset(seed=seed)
    obs = obs.astype(np.float32)
    states_list: list[np.ndarray] = [obs]
    actions_list: list[np.ndarray] = []
    rewards: list[float] = []
    done = False

    while not done:
        h_states, h_actions, h_act_mask = build_history_window(
            states=states_list,
            actions=actions_list,
            context_length=context_length,
            act_dim=env.spec.act_dim,
        )
        h_states_t = torch.as_tensor(h_states, dtype=torch.float32, device=device).unsqueeze(0)
        h_actions_t = torch.as_tensor(h_actions, dtype=torch.float32, device=device).unsqueeze(0)
        h_act_mask_t = torch.as_tensor(h_act_mask, dtype=torch.bool, device=device).unsqueeze(0)

        norm_h = normalization.normalize_obs(h_states_t)
        context = context_encoder(norm_h, h_actions_t, history_action_mask=h_act_mask_t)

        current_state_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        norm_state = normalization.normalize_obs(current_state_t)
        features = torch.cat([norm_state, context.pooled], dim=-1)

        if deterministic:
            mean, _ = actor(features)
            noise_flat = actor.action_magnitude * torch.tanh(mean)
        else:
            noise_flat, _ = actor.sample(features)

        initial_noise = noise_flat.reshape(1, action_horizon, env.spec.act_dim)
        condition = PolicyCondition(context=context, current_state=norm_state)
        action_chunk = diffusion_policy.sample_action_chunk_from_noise(
            condition=condition,
            initial_noise=initial_noise,
            num_steps=num_policy_flow_steps,
        )

        for step_action in action_chunk.squeeze(0):
            action = np.clip(step_action.cpu().numpy(), env.spec.action_low, env.spec.action_high)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            actions_list.append(action.astype(np.float32))
            states_list.append(next_obs.astype(np.float32))
            obs = next_obs.astype(np.float32)
            rewards.append(float(reward))
            done = terminated or truncated
            if done or (max_steps is not None and len(rewards) >= max_steps):
                done = True
                break

    return Episode(
        states=torch.zeros(1),
        actions=torch.zeros(1),
        rewards=torch.tensor(rewards, dtype=torch.float32),
        dones=torch.zeros(len(rewards)),
    )
