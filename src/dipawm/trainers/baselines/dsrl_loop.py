from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from dipawm.config import BaselineDsrlConfig
from dipawm.data import load_offline_episodes
from dipawm.data.normalization import Normalization
from dipawm.data.transition_buffer import TransitionReplayBuffer
from dipawm.envs import GymEnv, make_gym_env
from dipawm.models.dsrl import DsrlActor, DsrlCritic
from dipawm.models.policy.baseline_flow import BaselineFlowPolicy
from dipawm.rollout.dsrl import collect_baseline_dsrl_episode
from dipawm.utils import maybe_compile, resolve_device, seed_everything

from .dsrl import BaselineDsrlTrainer


def run_baseline_dsrl(config: BaselineDsrlConfig, env: GymEnv | None = None) -> None:
    seed_everything(config.seed)
    device = resolve_device(config.device)

    if config.dataset_path is None:
        raise ValueError("BaselineDsrlConfig requires dataset_path for normalization fitting.")
    episodes = load_offline_episodes(config.dataset_path)
    if not episodes:
        raise ValueError("Normalization dataset is empty.")
    obs_dim = episodes[0].states.shape[-1]
    act_dim = episodes[0].actions.shape[-1]
    normalization = Normalization().to(device)
    del episodes

    noise_dim = config.action_horizon * act_dim

    policy = BaselineFlowPolicy(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=config.policy_hidden_dim,
        depth=config.policy_depth,
        num_heads=config.policy_num_heads,
        action_horizon=config.action_horizon,
    ).to(device).eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    policy = maybe_compile(policy)

    actor = DsrlActor(
        feature_dim=obs_dim,
        action_horizon=config.action_horizon,
        act_dim=act_dim,
        hidden_dim=config.actor_hidden_dim,
        num_layers=config.actor_num_layers,
        action_magnitude=config.action_magnitude,
    ).to(device)

    critic = DsrlCritic(
        feature_dim=obs_dim,
        noise_dim=noise_dim,
        hidden_dim=config.critic_hidden_dim,
        num_layers=config.critic_num_layers,
    ).to(device)
    target_critic = copy.deepcopy(critic).eval()
    for p in target_critic.parameters():
        p.requires_grad_(False)

    actor = maybe_compile(actor)
    critic = maybe_compile(critic)
    target_critic = maybe_compile(target_critic)

    log_alpha = torch.zeros(1, requires_grad=True, device=device)
    target_entropy = config.target_entropy if config.target_entropy is not None else -float(noise_dim)

    trainer = BaselineDsrlTrainer(
        actor=actor,
        critic=critic,
        target_critic=target_critic,
        normalization=normalization,
        log_alpha=log_alpha,
        actor_optimizer=torch.optim.AdamW(actor.parameters(), lr=config.actor_lr),
        critic_optimizer=torch.optim.AdamW(critic.parameters(), lr=config.critic_lr),
        alpha_optimizer=torch.optim.AdamW([log_alpha], lr=config.alpha_lr),
        tau=config.tau,
        target_entropy=target_entropy,
    )

    buffer = TransitionReplayBuffer(
        capacity=config.replay_buffer_capacity,
        obs_dim=obs_dim,
        noise_dim=noise_dim,
    )

    owned_env = env is None
    if env is None:
        env = make_gym_env(config.env_id)

    log_dir = config.output_root / config.experiment_name / f"seed{config.seed}"
    writer = SummaryWriter(log_dir=str(log_dir))
    final_metrics: dict[str, float] = {}
    ep = 0
    try:
        print(f"Warming up replay buffer to {config.warmup_steps} transitions …")
        while len(buffer) < config.warmup_steps:
            collect_baseline_dsrl_episode(
                env=env,
                policy=policy,
                actor=actor,
                normalization=normalization,
                buffer=buffer,
                action_horizon=config.action_horizon,
                num_policy_flow_steps=config.num_policy_flow_steps,
                gamma=config.gamma,
                device=device,
                seed=config.seed + ep,
                explore_random=True,
            )
            ep += 1

        print(f"Starting DSRL baseline training for {config.train_steps} steps …")
        for step in range(config.train_steps):
            if step % config.collect_every == 0:
                collect_baseline_dsrl_episode(
                    env=env,
                    policy=policy,
                    actor=actor,
                    normalization=normalization,
                    buffer=buffer,
                    action_horizon=config.action_horizon,
                    num_policy_flow_steps=config.num_policy_flow_steps,
                    gamma=config.gamma,
                    device=device,
                    seed=config.seed + 10000 + ep,
                    explore_random=False,
                )
                ep += 1

            batch = buffer.sample(config.batch_size, device=device)
            final_metrics = trainer.update(batch)

            if step % config.log_every == 0:
                print(f"  step={step} | " + " | ".join(f"{k}={v:.4f}" for k, v in final_metrics.items()))
                for k, v in final_metrics.items():
                    writer.add_scalar(f"train/{k}", v, step)

            if config.save_every > 0 and (step + 1) % config.save_every == 0:
                _save_baseline_dsrl_artifacts(config, actor, critic, policy, normalization, log_alpha, step)

    finally:
        writer.close()
        _save_baseline_dsrl_artifacts(
            config, actor, critic, policy, normalization, log_alpha, config.train_steps - 1
        )
        if owned_env:
            env.close()
    print("Baseline DSRL training complete.")


def _save_baseline_dsrl_artifacts(
    config: BaselineDsrlConfig,
    actor: DsrlActor,
    critic: DsrlCritic,
    policy: BaselineFlowPolicy,
    normalization: Normalization,
    log_alpha: torch.Tensor,
    step: int,
) -> None:
    tag = config.dataset_id or config.env_id
    save_dir = Path(config.artifact_root) / "checkpoints" / "baselines" / "dsrl" / tag
    save_dir.mkdir(parents=True, exist_ok=True)
    artifact_id = f"baseline_dsrl_{config.env_id}_seed{config.seed}"
    path = save_dir / f"{artifact_id}_step{step:06d}.pt"
    torch.save(
        {
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
            "policy": policy.state_dict(),
            "normalization": normalization.state_dict(),
            "log_alpha": log_alpha.item(),
            "config": config,
            "step": step,
        },
        path,
    )
    print(f"  Saved checkpoint -> {path}")
