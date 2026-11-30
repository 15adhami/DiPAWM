from __future__ import annotations

import torch
import torch.nn.functional as F

Tensor = torch.Tensor


def symlog(x: Tensor) -> Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: Tensor) -> Tensor:
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)


class SymLogTwoHotLoss:
    """Symlog two-hot distributional loss (DreamerV3 / STORM style).

    Bins are symexp-spaced in natural value space, symmetric around 0, spanning
    [symexp(lower_bound), symexp(-lower_bound)] — i.e. for lower_bound=-20 the
    bins cover roughly [-485M, +485M] with dense packing near 0.

    Targets are passed in their natural (uncompressed) scale — no symlog is applied
    internally.  Both the value head (lambda returns) and the reward head (raw
    rewards) pass natural-scale targets directly; the symexp-spaced bins already
    handle the dynamic range, so no external normalizer is needed. Interpolation
    is linear in natural value space, matching DreamerV3's TwoHot implementation.

    Works with any leading batch dimensions; bins must be on the last axis of logits.
    Returns per-element cross-entropy with the same leading shape as targets.
    """

    def __init__(
        self,
        num_bins: int,
        lower_bound: float = -20.0,
        upper_bound: float = 20.0,  # kept for API compat; ignored (bins are symmetric)
        label_smoothing: float = 0.0,
    ) -> None:
        self.num_bins = num_bins
        self.label_smoothing = label_smoothing
        # Build symexp-spaced bins in natural value space (DreamerV3 style).
        if num_bins % 2 == 1:
            half = torch.linspace(lower_bound, 0.0, (num_bins - 1) // 2 + 1)
            half = symexp(half)
            self._bins_cpu = torch.cat([half, -half[:-1].flip(0)], dim=0)
        else:
            half = torch.linspace(lower_bound, 0.0, num_bins // 2)
            half = symexp(half)
            self._bins_cpu = torch.cat([half, -half.flip(0)], dim=0)

    def __call__(self, logits: Tensor, targets: Tensor) -> Tensor:
        """logits: [..., num_bins], targets: [..., 1] → [..., 1] per-element loss.

        Targets are in natural (uncompressed) space.  Interpolation is linear in
        natural value space, matching DreamerV3 TwoHot.loss().
        """
        bins = self._bins_cpu.to(logits.device)
        t = targets.clamp(bins[0], bins[-1])

        lower_idx = (t >= bins).long().sum(dim=-1, keepdim=True).sub(1).clamp(0, self.num_bins - 2)
        upper_idx = lower_idx + 1

        lower_val = bins[lower_idx]
        upper_val = bins[upper_idx]
        dist_to_lower = (t - lower_val).abs()
        dist_to_upper = (upper_val - t).abs()
        total = (dist_to_lower + dist_to_upper).clamp(min=1e-8)
        lower_w = dist_to_upper / total
        upper_w = dist_to_lower / total

        two_hot = torch.zeros_like(logits)
        two_hot.scatter_(-1, lower_idx, lower_w)
        two_hot.scatter_(-1, upper_idx, upper_w)

        if self.label_smoothing > 0.0:
            two_hot = (1.0 - self.label_smoothing) * two_hot + self.label_smoothing / self.num_bins

        log_probs = F.log_softmax(logits, dim=-1)
        return -(two_hot * log_probs).sum(dim=-1, keepdim=True)

    def decode(self, logits: Tensor) -> Tensor:
        """Expected natural-space value, computed via symmetric weighted sum.

        The symmetric formulation (DreamerV3 TwoHot.pred) pairs left and right
        bins before summing, which eliminates floating-point accumulation bias
        that would otherwise produce a non-zero mean for symmetric distributions.
        """
        bins = self._bins_cpu.to(logits.device)
        probs = F.softmax(logits, dim=-1)
        n = self.num_bins
        if n % 2 == 1:
            m = (n - 1) // 2
            p1, p2, p3 = probs[..., :m], probs[..., m:m+1], probs[..., m+1:]
            b1, b2, b3 = bins[:m], bins[m:m+1], bins[m+1:]
            wavg = (p2 * b2).sum(dim=-1, keepdim=True) + (
                (p1 * b1).flip(-1) + p3 * b3
            ).sum(dim=-1, keepdim=True)
        else:
            p1, p2 = probs[..., :n // 2], probs[..., n // 2:]
            b1, b2 = bins[:n // 2], bins[n // 2:]
            wavg = ((p1 * b1).flip(-1) + p2 * b2).sum(dim=-1, keepdim=True)
        return wavg
