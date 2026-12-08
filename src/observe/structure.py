"""Read metadata from the model's text backbone."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


_TEXT_BLOCK_PATHS = (
    "model.language_model.layers",
    "language_model.model.layers",
    "language_model.layers",
    "model.layers",
    "transformer.h",
    "layers",
    "blocks",
)


def _text_blocks(
    model: nn.Module, block_path: str | None
) -> tuple[str, nn.ModuleList | nn.Sequential]:
    paths = (block_path,) if block_path is not None else _TEXT_BLOCK_PATHS
    for path in paths:
        try:
            blocks = model.get_submodule(path)
        except AttributeError:
            continue
        if isinstance(blocks, (nn.ModuleList, nn.Sequential)) and len(blocks):
            return path, blocks
    details = f"at {block_path!r}" if block_path is not None else "at the known text backbone paths"
    raise ValueError(f"No nonempty transformer block container {details}. Pass block_path explicitly.")


def _module_metadata(name: str, module: nn.Module) -> dict[str, Any]:
    weight = getattr(module, "weight", None)
    return {
        "name": name,
        "type": type(module).__name__,
        "parameter_count": sum(p.numel() for p in module.parameters(recurse=False)),
        "weight_shape": list(weight.shape) if isinstance(weight, torch.Tensor) else None,
        "weight_dtype": str(weight.dtype) if isinstance(weight, torch.Tensor) else None,
    }


def inspect_structure(model: nn.Module, *, block_path: str | None = None) -> dict[str, Any]:
    """Return JSON-ready names, types, shapes, dtypes, and parameter counts."""
    path, blocks = _text_blocks(model, block_path)
    records = []
    for key, block in blocks.named_children():
        name = f"{path}.{key}" if path else key
        records.append(
            {
                "name": name,
                "type": type(block).__name__,
                "parameter_count": sum(p.numel() for p in block.parameters()),
                "modules": [
                    _module_metadata(f"{name}.{relative_name}", child)
                    for relative_name, child in block.named_modules()
                    if relative_name
                ],
            }
        )
    return {
        "model_type": type(model).__name__,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "block_path": path,
        "block_count": len(blocks),
        "blocks": records,
    }
