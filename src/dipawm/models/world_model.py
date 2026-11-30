from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from dipawm.models.context import ContextEncoder
from dipawm.models.dynamics import MeanFlowDynamicsAdapter


@dataclass(slots=True)
class WorldModelComponents:
    context_encoder: ContextEncoder
    dynamics_adapter: MeanFlowDynamicsAdapter


class WorldModel(nn.Module):
    """Thin wrapper around context encoder and dynamics adapter."""

    def __init__(self, context_encoder: ContextEncoder, dynamics_adapter: MeanFlowDynamicsAdapter) -> None:
        super().__init__()
        self.context_encoder = context_encoder
        self.dynamics_adapter = dynamics_adapter

