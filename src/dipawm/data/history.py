"""History windows: what the context encoder sees at one time step.

A window has context_length slots and ends at the newest state.  Slot i holds a
state and the action taken from it.  The newest state has no action yet, so the
last action slot is empty.  Slots before the start of the episode are zero.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

Tensor = torch.Tensor


def build_history_window(
    states: Tensor | Sequence[np.ndarray],
    actions: Tensor | Sequence[np.ndarray],
    context_length: int,
    act_dim: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build the window that ends at states[-1].

    states holds the episode's states up to the current one, and actions[i] is
    the action taken from states[i], so there is one action fewer than states.
    Both may be stacked tensors or lists of per-step arrays.

    Returns (history_states [L, obs_dim], history_actions [L, act_dim],
    history_action_mask [L]).
    """
    if len(states) == 0:
        raise ValueError("At least one state is required to build a history window.")
    if len(actions) != len(states) - 1:
        raise ValueError(
            f"Expected one action fewer than states, got {len(states)} states and {len(actions)} actions."
        )

    num_states = min(len(states), context_length)
    pad = context_length - num_states
    recent_states = _stack_steps(states[len(states) - num_states:])

    history_states = recent_states.new_zeros((context_length, recent_states.shape[-1]))
    history_states[pad:] = recent_states
    history_actions = recent_states.new_zeros((context_length, act_dim))
    history_action_mask = torch.zeros(context_length, dtype=torch.bool, device=recent_states.device)
    if num_states > 1:
        history_actions[pad:-1] = _stack_steps(actions[len(actions) - (num_states - 1):])
        history_action_mask[pad:-1] = True
    return history_states, history_actions, history_action_mask


def state_mask_from_action_mask(history_action_mask: Tensor) -> Tensor:
    """Which slots hold real states, shape [..., L].

    Every real state except the newest has the real action taken from it; the
    newest state is always the last slot.
    """
    state_mask = history_action_mask.clone()
    state_mask[..., -1] = True
    return state_mask


def _stack_steps(steps: Tensor | Sequence[np.ndarray]) -> Tensor:
    if isinstance(steps, torch.Tensor):
        return steps
    return torch.from_numpy(np.stack(steps, axis=0).astype(np.float32))
