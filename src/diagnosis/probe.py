"""Measure the local output error of a reference pruning mask."""

from __future__ import annotations

import math
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

import torch


MASK_RULE = "rowwise_lowest_d1_scores"
EPSILON = 1e-12


class LinearProbe:
    """Use captured activations and remove the lowest D1 scores in each row."""

    def __init__(self, snapshot: dict[str, Any]) -> None:
        self.weight = snapshot["weight"]
        self.scores = snapshot["importance"]
        if (
            self.weight.ndim != 2 or not self.weight.numel()
            or self.scores.shape != self.weight.shape
            or self.scores.is_complex() or not torch.isfinite(self.scores).all().item()
        ):
            raise ValueError("Provide a nonempty weight matrix and matching real, finite D1 scores.")

        capture = snapshot["captures"][0]
        inputs, outputs = capture["input"], capture["output"]
        valid = snapshot["token_mask"]
        if (
            valid.dtype != torch.bool or not valid.any().item()
            or inputs.shape != (*valid.shape, self.weight.shape[1])
            or outputs.shape != (*valid.shape, self.weight.shape[0])
        ):
            raise ValueError("The capture must align with the weight matrix and contain valid tokens.")
        self.inputs = inputs[valid].float()
        self.output_energy = outputs[valid].float().square().sum(dtype=torch.float64).item()
        if not math.isfinite(self.output_energy):
            raise ValueError("Captured output energy must be finite.")
        self.parent_mask = snapshot.get("parent_mask")
        if self.parent_mask is None:
            if snapshot.get("parent_pruned", 0):
                raise ValueError("Trial pruning of a sparse parent requires its keep mask.")
            self.parent_removed = torch.zeros(self.weight.shape[0], dtype=torch.int64)
        else:
            if self.parent_mask.shape != self.weight.shape or self.parent_mask.dtype != torch.bool:
                raise ValueError("The parent keep mask must be boolean and match the weight matrix.")
            self.parent_removed = (~self.parent_mask).sum(dim=1)
        self._order = None
        self._errors = {0: 0.0}

    def removed_per_row(self, rate: float) -> int:
        if not 0.0 <= rate <= 1.0:
            raise ValueError("Sparsity rates must be in [0, 1].")
        return int(Decimal(str(rate)) * self.weight.shape[1])

    def mask_rule(self, rates: Sequence[float]) -> dict[str, Any]:
        return {
            "name": MASK_RULE,
            "removed_per_row": [self.removed_per_row(rate) for rate in rates],
            "tie_break": "lower input column index first",
            "epsilon": EPSILON,
        }

    def realized_sparsity(self, rate: float) -> float:
        target = self.removed_per_row(rate)
        return self.parent_removed.clamp_min(target).sum().item() / self.weight.numel()

    @torch.no_grad()
    def measure(self, rate: float) -> float:
        """Return ||X (W - W_masked)^T||² / (||Y||² + epsilon)."""
        count = self.removed_per_row(rate)
        if count in self._errors:
            return self._errors[count]
        additional = (count - self.parent_removed).clamp_min(0)
        width = int(additional.max())
        if not width:
            self._errors[count] = 0.0
            return 0.0
        if self._order is None:
            ranking = self.scores
            if self.parent_mask is not None:
                if not ranking.is_floating_point():
                    ranking = ranking.to(torch.float64)
                ranking = ranking.masked_fill(~self.parent_mask, float("inf"))
            self._order = ranking.argsort(dim=1, stable=True)

        residual_energy = 0.0
        positions = torch.arange(width)
        for start in range(0, self.weight.shape[0], 512):
            rows = slice(start, start + 512)
            dropped = torch.zeros_like(self.weight[rows], dtype=torch.bool)
            dropped.scatter_(1, self._order[rows, :width], positions < additional[rows, None])
            delta = torch.where(dropped, self.weight[rows].float(), 0.0)
            residual = self.inputs @ delta.T
            residual_energy += residual.square().sum(dtype=torch.float64).item()
        error = residual_energy / (self.output_energy + EPSILON)
        if not math.isfinite(error):
            raise ValueError("Reference pruning error is nonfinite.")
        self._errors[count] = error
        return error
