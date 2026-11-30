from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

import torch


class OptimizerLike(Protocol):
    def zero_grad(self, set_to_none: bool = True) -> None: ...

    def step(self) -> None: ...


@dataclass(slots=True)
class AdamWConfig:
    lr: float = 3e-4
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 1e-2


class SimpleAdamW:
    """Minimal AdamW fallback that avoids torch.optim import-time issues."""

    def __init__(self, params: Iterable[torch.nn.Parameter], config: AdamWConfig | None = None) -> None:
        self.params = [param for param in params if param.requires_grad]
        self.config = config or AdamWConfig()
        self._step = 0
        self._m = [torch.zeros_like(param) for param in self.params]
        self._v = [torch.zeros_like(param) for param in self.params]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for param in self.params:
            if param.grad is None:
                continue
            if set_to_none:
                param.grad = None
            else:
                param.grad.zero_()

    def step(self) -> None:
        self._step += 1
        beta1, beta2 = self.config.betas

        for index, param in enumerate(self.params):
            if param.grad is None:
                continue
            grad = param.grad
            self._m[index].mul_(beta1).add_(grad, alpha=1 - beta1)
            self._v[index].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

            bias_correction1 = 1 - beta1**self._step
            bias_correction2 = 1 - beta2**self._step
            m_hat = self._m[index] / bias_correction1
            v_hat = self._v[index] / bias_correction2

            if self.config.weight_decay != 0:
                param.data.mul_(1 - self.config.lr * self.config.weight_decay)
            param.data.addcdiv_(m_hat, v_hat.sqrt().add_(self.config.eps), value=-self.config.lr)


def create_adamw(
    params: Iterable[torch.nn.Parameter],
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    weight_decay: float = 1e-2,
    eps: float = 1e-8,
) -> OptimizerLike:
    params = list(params)
    return torch.optim.AdamW(params, lr=lr, betas=(beta1, beta2), weight_decay=weight_decay, eps=eps)



class CompositeOptimizer:
    """Combines multiple OptimizerLike instances into one.

    Useful when different parameter groups need different learning rates but
    torch.optim.AdamW's parameter-group API is unavailable (e.g. broken
    torch._dynamo import).  zero_grad and step are forwarded to every
    constituent optimizer in insertion order.
    """

    def __init__(self, optimizers: list[OptimizerLike]) -> None:
        self._optimizers = optimizers

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self._optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self._optimizers:
            opt.step()

    def state_dict(self) -> dict:
        return {"optimizers": [opt.state_dict() for opt in self._optimizers]}

    def load_state_dict(self, state: dict) -> None:
        for opt, opt_state in zip(self._optimizers, state["optimizers"]):
            opt.load_state_dict(opt_state)
