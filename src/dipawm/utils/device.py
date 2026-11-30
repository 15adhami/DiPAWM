"""Torch device selection."""

from __future__ import annotations

import torch


def resolve_device(requested: str) -> torch.device:
    """Return the requested torch device, raising if it is a GPU that cannot be used.

    There is deliberately no CPU fallback: a run that asks for a GPU either gets
    that GPU or stops before doing any work.
    """
    device = torch.device(requested)
    if device.type != "cuda":
        return device
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"Device {requested!r} was requested, but CUDA is not available to this PyTorch "
            f"(torch {torch.__version__}, built for CUDA {torch.version.cuda}). "
            "Fix the GPU setup, or set the device to 'cpu' (--device cpu) to run on the CPU."
        )
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise RuntimeError(
            f"Device {requested!r} was requested, but only {torch.cuda.device_count()} CUDA device(s) are visible."
        )
    return device
