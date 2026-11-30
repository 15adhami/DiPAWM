from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from dipawm.data.schemas import WorldModelBatch
from dipawm.objectives import MeanFlowWorldModelLoss
from dipawm.utils.optim import OptimizerLike


@dataclass(slots=True)
class Stage0Trainer:
    context_encoder: nn.Module
    dynamics_adapter: nn.Module
    optimizer: OptimizerLike
    objective: MeanFlowWorldModelLoss
    dynamics_adapter_ema: nn.Module | None = None
    ema_tau: float = 0.9999
    grad_clip_norm: float = 1.0

    def train_step(self, batch: WorldModelBatch) -> dict[str, float]:
        self.context_encoder.train()
        self.dynamics_adapter.train()

        losses = self.objective(
            context_encoder=self.context_encoder,
            dynamics_adapter=self.dynamics_adapter,
            batch=batch,
        )
        self.optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.context_encoder.parameters()) + list(self.dynamics_adapter.parameters()),
            max_norm=self.grad_clip_norm,
        )
        self.optimizer.step()

        if self.dynamics_adapter_ema is not None:
            with torch.no_grad():
                for p_ema, p_live in zip(self.dynamics_adapter_ema.parameters(), self.dynamics_adapter.parameters()):
                    p_ema.data.lerp_(p_live.data, 1.0 - self.ema_tau)

        with torch.no_grad():
            ctx_pnorm = sum(p.data.norm().item() ** 2 for p in self.context_encoder.parameters()) ** 0.5
            dyn_pnorm = sum(p.data.norm().item() ** 2 for p in self.dynamics_adapter.parameters()) ** 0.5
            dyn_sub_norms = {
                name: sum(p.data.norm().item() ** 2 for p in child.parameters()) ** 0.5
                for name, child in self.dynamics_adapter.named_children()
            }
            for comp in ("self_attn", "ada_mod", "norm2", "cross_attn", "ffn"):
                sq = sum(
                    p.data.norm().item() ** 2
                    for block in self.dynamics_adapter.blocks
                    for p in getattr(block, comp).parameters()
                )
                dyn_sub_norms[f"blocks_{comp}"] = sq ** 0.5

        result = {name: value.detach().item() for name, value in losses.items()}
        result["ctx_pnorm"] = ctx_pnorm
        result["dyn_pnorm"] = dyn_pnorm
        for name, norm in dyn_sub_norms.items():
            result[f"dyn_{name}_norm"] = norm
        return result
