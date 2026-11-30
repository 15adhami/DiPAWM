"""Platform-gated torch.compile helper."""

from __future__ import annotations

import platform
from typing import TypeVar

from torch import nn

ModuleT = TypeVar("ModuleT", bound=nn.Module)


def maybe_compile(module: ModuleT) -> ModuleT:
    """Compile ``module`` in place on Linux; return it unchanged elsewhere.

    Uses ``nn.Module.compile()`` (in-place, torch>=2.1) rather than the
    ``torch.compile(module)`` wrapper: the wrapper forwards attribute access
    for custom methods (e.g. ``.sample()``, ``.distribution()``) to the raw
    ``_orig_mod`` via ``__getattr__``, rebinding ``self`` so nested ``self(...)``
    calls inside those methods never hit the compiled path. Compiling in place
    keeps ``self`` identical everywhere, so custom methods benefit too, and
    ``state_dict()``/``load_state_dict()`` stay unaffected (no wrapper class).

    Triton/TorchInductor support on Windows is immature, so compilation is
    restricted to Linux to avoid breaking Windows dev runs.
    """
    if platform.system() != "Linux":
        return module
    module.compile()
    return module
