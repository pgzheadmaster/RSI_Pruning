"""Read raw input and output tensors from one model forward pass."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn


def _input_device(model: nn.Module) -> torch.device:
    embeddings = getattr(model, "get_input_embeddings", None)
    if callable(embeddings):
        weight = getattr(embeddings(), "weight", None)
        if isinstance(weight, torch.Tensor) and not weight.is_meta:
            return weight.device
    parameter = next(model.parameters(), None)
    return parameter.device if parameter is not None else torch.device("cpu")


@torch.no_grad()
def read_activations(
    model: nn.Module,
    batch: Mapping[str, Any],
    module_names: str | Sequence[str],
    *,
    input_device: torch.device | str | None = None,
) -> dict[str, list[dict[str, torch.Tensor]]]:
    """Return detached CPU copies for each call to the selected linear layers.

    The batch is passed as keyword arguments to the model. Captures are ordered
    by call within each layer and preserve the tensors' forward-pass shapes.
    """
    names = (module_names,) if isinstance(module_names, str) else tuple(module_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("Choose one or more distinct module paths.")

    modules = {name: model.get_submodule(name) for name in names}
    for name, module in modules.items():
        if not isinstance(module, nn.Linear):
            raise TypeError(f"{name!r} is not a torch.nn.Linear module.")

    device = _input_device(model) if input_device is None else torch.device(input_device)
    arguments = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }
    captures: dict[str, list[dict[str, torch.Tensor]]] = {name: [] for name in names}

    def make_hook(name: str):
        def capture(_module, args, kwargs, output) -> None:
            source = args[0] if args else kwargs.get("input")
            captures[name].append(
                {
                    "input": source.detach().to(device="cpu", copy=True),
                    "output": output.detach().to(device="cpu", copy=True),
                }
            )

        return capture

    training_modes = [(module, module.training) for module in model.modules()]
    handles = []
    try:
        model.eval()
        for name, module in modules.items():
            handles.append(module.register_forward_hook(make_hook(name), with_kwargs=True))
        model(**arguments)
    finally:
        for handle in handles:
            handle.remove()
        for module, training in training_modes:
            module.training = training
    return captures
