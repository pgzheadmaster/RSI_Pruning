"""Read weights from named modules."""

from __future__ import annotations

import torch
from torch import nn


def read_weight(
    model: nn.Module,
    module_name: str,
    *,
    selection: tuple[int | slice, ...] | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return a detached copy of the weight or the requested slice."""
    module = model.get_submodule(module_name)
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.is_meta:
        raise ValueError(f"{module_name!r} has no materialized weight tensor.")
    weight = weight.detach()
    if selection is not None:
        weight = weight[selection]
    return weight.to(device=device, copy=True)
