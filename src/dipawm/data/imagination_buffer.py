from __future__ import annotations

from dataclasses import fields

import torch

from .schemas import ContextEncoding, ImaginationRolloutBatch


class ImaginationBuffer:
    """Short-lived imagined rollout buffer for IID minibatch sampling."""

    def __init__(self) -> None:
        self._batches: list[ImaginationRolloutBatch] = []

    def add(self, batch: ImaginationRolloutBatch) -> None:
        self._batches.append(batch)

    def clear(self) -> None:
        self._batches.clear()

    def __len__(self) -> int:
        return sum(batch.current_state.shape[0] for batch in self._batches)

    def sample(self, batch_size: int) -> ImaginationRolloutBatch:
        merged = self.as_batch()
        total = merged.current_state.shape[0]
        if batch_size > total:
            raise ValueError("Requested imagination minibatch is larger than stored data.")
        indices = torch.randint(total, size=(batch_size,))
        return _index_imagination_batch(merged, indices)

    def as_batch(self) -> ImaginationRolloutBatch:
        if not self._batches:
            raise RuntimeError("Cannot merge an empty imagination buffer.")

        def cat_attr(name: str):
            values = [getattr(batch, name) for batch in self._batches]
            if values[0] is None:
                return None
            if isinstance(values[0], ContextEncoding):
                return ContextEncoding.cat(values)
            return torch.cat(values, dim=0)

        merged_values = {field.name: cat_attr(field.name) for field in fields(ImaginationRolloutBatch)}
        return ImaginationRolloutBatch(**merged_values)


def _index_imagination_batch(batch: ImaginationRolloutBatch, indices: torch.Tensor) -> ImaginationRolloutBatch:
    values = {}
    for field in fields(ImaginationRolloutBatch):
        value = getattr(batch, field.name)
        if isinstance(value, torch.Tensor):
            values[field.name] = value[indices]
        elif isinstance(value, ContextEncoding):
            values[field.name] = value[indices]
        else:
            values[field.name] = value
    return ImaginationRolloutBatch(**values)
