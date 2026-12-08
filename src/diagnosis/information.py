"""Expose a calibration observation to a tensor program."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

from observe import inspect_structure, read_activations, read_weight


def capture_information(
    model: nn.Module, batch: Mapping[str, Any], module: str
) -> dict[str, Any]:
    """Capture the actual parent weights and one calibrated forward."""
    return capture_modules(model, batch, (module,))[0]


def capture_modules(
    model: nn.Module, batch: Mapping[str, Any], modules: Sequence[str],
) -> list[dict[str, Any]]:
    """Capture observations for the selected modules in one forward pass."""
    structure = inspect_structure(model)
    metadata = {
        item["name"]: {**item, "block": block["name"], "block_count": structure["block_count"]}
        for block in structure["blocks"]
        for item in block["modules"]
    }
    for module in modules:
        if module not in metadata:
            raise ValueError(f"{module!r} is not in the observed text backbone.")
    captures = read_activations(model, batch, modules)
    mask = batch.get("attention_mask")
    if mask is None:
        mask = torch.ones_like(batch["input_ids"], dtype=torch.bool)
    mask = mask.detach().to(device="cpu", dtype=torch.bool, copy=True)
    observations = []
    for module in modules:
        if not captures[module]:
            raise ValueError(f"No activations were observed for {module!r}.")
        observations.append({
            "module": module,
            "metadata": metadata[module],
            "weight": read_weight(model, module),
            "captures": captures[module],
            "token_mask": mask,
        })
    return observations


class Information:
    """One target module's read API inside an isolated tensor process."""

    def __init__(self, snapshot: dict[str, Any]) -> None:
        self._snapshot = snapshot

    def _check_module(self, module: str) -> None:
        if module != self._snapshot["module"]:
            raise ValueError(f"Observation is bound to {self._snapshot['module']!r}.")

    def structure(self, module: str) -> dict[str, Any]:
        self._check_module(module)
        return self._snapshot["metadata"]

    def weight(
        self, module: str, selection: tuple[int | slice, ...] | None = None
    ) -> torch.Tensor:
        self._check_module(module)
        weight = self._snapshot["weight"]
        return weight if selection is None else weight[selection]

    def input(self, module: str, call: int = 0) -> torch.Tensor:
        self._check_module(module)
        return self._snapshot["captures"][call]["input"]

    def output(self, module: str, call: int = 0) -> torch.Tensor:
        self._check_module(module)
        return self._snapshot["captures"][call]["output"]

    def token_mask(self, module: str | None = None) -> torch.Tensor:
        if module is not None:
            self._check_module(module)
        return self._snapshot["token_mask"]

    def importance(self, module: str) -> torch.Tensor:
        self._check_module(module)
        return self._snapshot["importance"]

    def probe_points(self, module: str) -> dict[float, float]:
        self._check_module(module)
        return self._snapshot.get("probe_points", {})

    def context(self, module: str) -> dict[str, Any]:
        """Return the candidate's current diagnosis context."""
        self._check_module(module)
        return self._snapshot["sensitivity_context"]

    def parent_mask(self, module: str) -> torch.Tensor | None:
        """Return the known parent keep mask."""
        self._check_module(module)
        return self._snapshot.get("parent_mask")

    def trial_mask(self, module: str) -> torch.Tensor:
        """Return the fixed D2 reference keep mask using the supplied importance scores."""
        self._check_module(module)
        factory = self._snapshot.get("trial_mask_factory")
        if factory is None:
            raise ValueError("The D2 reference mask is available only in the audited sensitivity worker.")
        if "trial_mask" not in self._snapshot:
            self._snapshot["trial_mask"] = factory()
        return self._snapshot["trial_mask"]
