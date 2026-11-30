from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from dipawm.config import Stage2DsrlConfig
from dipawm.data.transition_buffer import ContextTransitionReplayBuffer
from dipawm.envs import GymEnv, make_gym_env
from dipawm.models.dsrl import DsrlActor, DsrlCritic
from dipawm.rollout.dsrl import collect_context_dsrl_episode
from dipawm.utils import load_diffusion_pretrain_checkpoint, load_stage1_checkpoint, maybe_compile, resolve_device, seed_everything

from .stage2_dsrl import Stage2DsrlTrainer


def run_stage2_dsrl(config: Stage2DsrlConfig, env: GymEnv | None = None) -> None:
    seed_everything(config.seed)
    device = resolve_device(config.device)

    owned_env = env is None
    if env is None:
        env = make_gym_env(config.env_id)

    obs_dim = env.spec.obs_dim
    act_dim = env.spec.act_dim

    context_encoder, _, normalization, stage1_config = load_stage1_checkpoint(
        checkpoint_path=config.stage1_world_model_checkpoint,
        obs_dim=obs_dim,
        act_dim=act_dim,
    )
    diffusion_policy, _ = load_diffusion_pretrain_checkpoint(
        checkpoint_path=config.diffusion_pretrain_checkpoint,
        obs_dim=obs_dim,
        act_dim=act_dim,
    )

    noise_dim = config.action_horizon * act_dim
    feature_dim = obs_dim + stage1_config.hidden_dim

    context_encoder = context_encoder.to(device).eval()
    for p in context_encoder.parameters():
        p.requires_grad_(False)
    context_encoder = maybe_compile(context_encoder)

    diffusion_policy = diffusion_policy.to(device).eval()
    for p in diffusion_policy.parameters():
        p.requires_grad_(False)
    diffusion_policy = maybe_compile(diffusion_policy)

    normalization = normalization.to(device)

    actor = DsrlActor(
        feature_dim=feature_dim,
        action_horizon=config.action_horizon,
        act_dim=act_dim,
        hidden_dim=config.actor_hidden_dim,
        num_layers=config.actor_num_layers,
        action_magnitude=config.action_magnitude,
    ).to(device)

    critic = DsrlCritic(
        feature_dim=feature_dim,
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

    trainer = Stage2DsrlTrainer(
        context_encoder=context_encoder,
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

    buffer = ContextTransitionReplayBuffer(
        capacity=config.replay_buffer_capacity,
        context_length=stage1_config.context_length,
        obs_dim=obs_dim,
        act_dim=act_dim,
        noise_dim=noise_dim,
    )

    log_dir = config.output_root / config.experiment_name / f"seed{config.seed}"
    writer = SummaryWriter(log_dir=str(log_dir))
    final_metrics: dict[str, float] = {}
    ep = 0
    try:
        print(f"Warming up replay buffer to {config.warmup_steps} transitions …")
        while len(buffer) < config.warmup_steps:
            collect_context_dsrl_episode(
                env=env,
                context_encoder=context_encoder,
                diffusion_policy=diffusion_policy,
                actor=actor,
                normalization=normalization,
                buffer=buffer,
                context_length=stage1_config.context_length,
                action_horizon=config.action_horizon,
                num_policy_flow_steps=config.num_policy_flow_steps,
                gamma=config.gamma,
                device=device,
                seed=config.seed + ep,
                explore_random=True,
            )
            ep += 1

        print(f"Starting Stage 2 DSRL training for {config.train_steps} steps …")
        for step in range(config.train_steps):
            if step % config.collect_every == 0:
                collect_context_dsrl_episode(
                    env=env,
                    context_encoder=context_encoder,
                    diffusion_policy=diffusion_policy,
                    actor=actor,
                    normalization=normalization,
                    buffer=buffer,
                    context_length=stage1_config.context_length,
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
                _save_stage2_dsrl_artifacts(config, actor, critic, log_alpha, step)

    finally:
        writer.close()
        _save_stage2_dsrl_artifacts(config, actor, critic, log_alpha, config.train_steps - 1)
        if owned_env:
            env.close()
    print("Stage 2 DSRL training complete.")


def _save_stage2_dsrl_artifacts(
    config: Stage2DsrlConfig,
    actor: DsrlActor,
    critic: DsrlCritic,
    log_alpha: torch.Tensor,
    step: int,
) -> None:
    tag = config.dataset_id or config.env_id
    save_dir = Path(config.artifact_root) / "checkpoints" / "stage2" / "dsrl" / tag
    save_dir.mkdir(parents=True, exist_ok=True)
    artifact_id = f"stage2_dsrl_{config.env_id}_seed{config.seed}"
    path = save_dir / f"{artifact_id}_step{step:06d}.pt"
    torch.save(
        {
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
            "log_alpha": log_alpha.item(),
            "config": config,
            "step": step,
        },
        path,
    )
    print(f"  Saved checkpoint -> {path}")
