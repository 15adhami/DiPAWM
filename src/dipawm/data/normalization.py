from __future__ import annotations

import torch

Tensor = torch.Tensor


def symlog(x: Tensor) -> Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: Tensor) -> Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x))


class Normalization:
    """Stateless symlog/symexp transform, matching DreamerV3's observation squashing.

    Holds no fitted statistics: symlog is a fixed, data-independent, monotonic
    squash, so it needs no stationary-distribution assumption and is safe online.
    """

    def normalize_obs(self, x: Tensor) -> Tensor:
        return symlog(x)

    def denormalize_obs(self, x: Tensor) -> Tensor:
        return symexp(x)

    def normalize_delta(self, x: Tensor) -> Tensor:
        return symlog(x)

    def denormalize_delta(self, x: Tensor) -> Tensor:
        return symexp(x)

    def to(self, device: torch.device | str) -> "Normalization":
        return self

    def state_dict(self) -> dict[str, Tensor]:
        return {}

    @classmethod
    def from_state_dict(cls, state_dict: dict[str, Tensor]) -> "Normalization":
        return cls()
