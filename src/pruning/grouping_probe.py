"""Compare two P2 grouping references against the same frozen Linear input."""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from diagnosis.validator import _validate_groups, run_program
from diagnosis.importance_observed import _make_program
from observe.activations import read_activations

from .live_programs import _proportional_counts, keep_for_groups


_METHODS = ("row_wise", "whole_matrix")
WANDA_EXPRESSION = "scores = W.abs() * input_l2"


def _assignment(module, info, count, method, parent=None):
    rows, cols = info["weight_shape"]
    if method == "row_wise":
        groups = [{"slice": [i, i + 1, 0, cols]} for i in range(rows)]
        capacities = [cols] * rows if parent is None else parent.sum(dim=1).tolist()
        budgets = _proportional_counts(capacities, count)
    else:
        groups, budgets = [{"slice": [0, rows, 0, cols]}], [count]
    checked = _validate_groups((groups, budgets), {**info, "newly_pruned": count}, parent)
    return {"module": module, **checked}


def _measure(x, weight, keep, energy, floor):
    removed_per_row = keep.shape[1] - keep.sum(dim=1)
    row_rate = removed_per_row.float() / keep.shape[1]
    residual = x @ weight.masked_fill(keep.to(weight.device), 0).T
    residual_energy = residual.square().sum(dim=0)
    channel_error = residual_energy / energy.clamp_min(floor)
    return {
        "actual_pruned": int(removed_per_row.sum()),
        "relative_squared_output_error": float(residual_energy.sum() / energy.sum().clamp_min(floor)),
        "channel_relative_error_p95": float(torch.quantile(channel_error, 0.95)),
        "channel_relative_error_p99": float(torch.quantile(channel_error, 0.99)),
        "row_sparsity_min": float(row_rate.min()),
        "row_sparsity_p50": float(torch.quantile(row_rate, 0.50)),
        "row_sparsity_p99": float(torch.quantile(row_rate, 0.99)),
        "row_sparsity_max": float(row_rate.max()),
        "rows_at_least_90pct_pruned": int((10 * removed_per_row >= 9 * keep.shape[1]).sum()),
        "rows_at_least_95pct_pruned": int((20 * removed_per_row >= 19 * keep.shape[1]).sum()),
        "fully_pruned_rows": int((removed_per_row == keep.shape[1]).sum()),
    }


def _probe_batch(observed, model):
    ids = observed.calibration_ids
    samples = min(4, len(ids))
    windows = [len(ids) * (2 * i + 1) // (2 * samples) for i in range(samples)]
    batch = {"input_ids": ids[windows, :512], "use_cache": False}
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        batch["logits_to_keep"] = 1
    return batch, windows


@torch.inference_mode()
def activation_relationships(observed, model, modules):
    """Summarize a deterministic 32-channel slice on the same C4 inputs as the probes."""
    result = {}
    width = 32

    def capture(name, count):
        channels = torch.linspace(0, count - 1, min(width, count)).round().long()

        def hook(_module, inputs):
            x = inputs[0].flatten(0, 1).index_select(1, channels.to(inputs[0].device)).float()
            centered = x - x.mean(dim=0)
            covariance = centered.T @ centered / len(x)
            variance = covariance.diagonal().clamp_min(0)
            rows, cols = torch.triu_indices(len(channels), len(channels), offset=1, device=x.device)
            scales = (variance[rows] * variance[cols]).sqrt()
            pairs = covariance[rows, cols]
            live = scales > 0
            corr = (pairs[live] / scales[live]).abs().clamp_max(1)
            covariance_rms = float(pairs.square().mean().sqrt()) if pairs.numel() else 0.0
            correlation_rms = float(corr.square().mean().sqrt()) if corr.numel() else 0.0
            correlation_p95 = float(torch.quantile(corr, 0.95)) if corr.numel() else 0.0
            result[name] = {"sampled_channels": len(channels), "valid_channel_pairs": int(corr.numel()),
                            "covariance_offdiag_rms": covariance_rms, "abs_correlation_rms": correlation_rms,
                            "abs_correlation_p95": correlation_p95}
        return hook

    batch, windows = _probe_batch(observed, model)
    batch["input_ids"] = batch["input_ids"].to(model.get_input_embeddings().weight.device)
    handles = []
    try:
        for name, info in modules.items():
            handles.append(model.get_submodule(name).register_forward_pre_hook(capture(name, info["weight_shape"][1])))
        model(**batch)
    finally:
        for handle in handles:
            handle.remove()
    if result.keys() != modules.keys():
        raise ValueError("The C4 replay missed some Linears while summarizing input relationships.")
    return {"modules": result, "window_ids": windows, "tokens": batch["input_ids"].numel()}


class GroupingProbe:
    def __init__(self, observed, model, work: Path, inputs, *, max_modules=6):
        self.observed, self.model, self.work, self.inputs = observed, model, work, inputs
        self.max_modules = max_modules
        self.results = {}

    def tool(self):
        return {
            "type": "function", "function": {
                "name": "compare_grouping",
                "description": "Compare row-wise and whole-matrix P2 grouping for one Linear at its exact P1 budget. "
                               "Uses the current D1 scores and the same C4 inputs for both masks. Returns overall "
                               "relative squared error, channel P95/P99 and row sparsity. Choose the target module.",
                "parameters": {"type": "object", "properties": {
                    "module": {"type": "string", "description": "Exact module name from list_modules."},
                }, "required": ["module"], "additionalProperties": False},
            },
        }, self.compare_grouping

    def _importance(self, module, weight, metadata, source=None):
        with TemporaryDirectory(dir=self.work, prefix="group-probe-") as directory:
            base = Path(directory)
            snapshot = base / "input.pt"
            torch.save({"module": module, "weight": weight, "metadata": metadata}, snapshot)
            run_program(source or self.inputs["importance_source"], "importance", snapshot, base / "job", timeout=45)
            return torch.load(base / "job/scores.pt", map_location="cpu", weights_only=True)

    def _metadata(self, module, info):
        norms = self.observed.norms[module]
        return {**self.observed.rows[module], **info, "input_l2": norms["input"], "output_l2": norms["output"]}

    def _linear_inputs(self, module, cpu_weight):
        batch, windows = _probe_batch(self.observed, self.model)
        tokens = batch["input_ids"]
        captures = read_activations(self.model, batch, module)[module]
        if len(captures) != 1 or captures[0]["input"].shape[:2] != tokens.shape:
            raise ValueError(f"Expected one aligned C4 activation capture for {module}.")
        device = self.model.get_submodule(module).weight.device
        weight = cpu_weight.to(device=device, dtype=torch.float32)
        x = captures[0]["input"].flatten(0, 1).to(device=device, dtype=torch.float32)
        energy = (x @ weight.T).square().sum(dim=0)
        floor = (energy.mean() * 1e-8).clamp_min(torch.finfo(torch.float32).tiny)
        return x, weight, energy, floor, tokens.numel(), windows

    @torch.inference_mode()
    def compare_grouping(self, module):
        if not isinstance(module, str) or module not in self.inputs["modules"]:
            raise ValueError("Choose an observed Linear by its exact name from list_modules.")
        if module in self.results:
            return self.results[module]
        if len(self.results) >= self.max_modules:
            raise ValueError(f"This session has compared the allowed {self.max_modules} distinct modules.")
        info = self.inputs["modules"][module]
        parent = self.observed.parent.keep(module) if info["parent_pruned"] else None
        count = self.inputs["counts"][module]
        cpu_weight = self.observed.weight(module)
        scores = self._importance(module, cpu_weight, self._metadata(module, info))
        x, weight, energy, floor, tokens, windows = self._linear_inputs(module, cpu_weight)
        results = {}
        for method in _METHODS:
            keep = keep_for_groups(scores, _assignment(module, info, count, method, parent), parent)
            results[method] = _measure(x, weight, keep, energy, floor)
            results[method]["newly_pruned"] = results[method]["actual_pruned"] - info["parent_pruned"]
            if results[method]["newly_pruned"] != count or (parent is not None and bool((keep & ~parent).any())):
                raise ValueError(f"{module}: trial mask did not match the P1 budget.")
        result = {"module": module, "block_index": info["block_index"], "prune_count": count,
                  "parent_pruned": info["parent_pruned"],
                  "tokens": tokens, "window_ids": windows, "low_energy_output_channels": int((energy < floor).sum()),
                  "metrics_are_fractions": True, "methods": results}
        a, b = (results[method] for method in _METHODS)
        result["lower_value"] = {
            metric: "tie" if a[metric] == b[metric] else _METHODS[0] if a[metric] < b[metric] else _METHODS[1]
            for metric in ("relative_squared_output_error", "channel_relative_error_p95", "channel_relative_error_p99",
                           "rows_at_least_90pct_pruned", "rows_at_least_95pct_pruned", "fully_pruned_rows")
        }
        self.results[module] = result
        return result


class DiagnosisProbe(GroupingProbe):
    """Probe D1 or D2 under one fixed row-wise selection rule on the current parent."""

    def __init__(self, observed, model, work, inputs, *, default_rate):
        super().__init__(observed, model, work, inputs, max_modules=4)
        self.default_rate = default_rate
        self.attempts = 0

    def tool(self, name):
        properties = {"module": {"type": "string", "description": "Exact Linear name from list_modules."}}
        if name == "compare_importance":
            properties["expression"] = {"type": "string", "maxLength": 1500}
            required = ["module", "expression"]
            describe = ("Compare your D1 expression (scores = ...) against Wanda at the same fixed row-wise "
                        "budget and parent C4 windows. Returns overall and channel tail errors and mask differences.")
        else:
            properties["additional_rate"] = {"type": "number", "minimum": 0.05, "maximum": 0.75}
            required = ["module"]
            describe = ("Measure local reconstruction damage using this session's actual D1 scores with row-wise "
                        "selection. Omit additional_rate to use the fixed target fraction of remaining weights.")
        return {"type": "function", "function": {"name": name, "description": describe, "parameters": {
            "type": "object", "properties": properties, "required": required, "additionalProperties": False,
        }}}, getattr(self, name)

    def _check(self, module, key):
        if module not in self.inputs["modules"]:
            raise ValueError("Choose an observed Linear by its exact name from list_modules.")
        if key not in self.results:
            if self.attempts >= 4:
                raise ValueError("This stage has reached its four local probe attempts.")
            self.attempts += 1

    def compare_importance(self, module, expression):
        if len(expression) > 1500:
            raise ValueError("Supply a D1 expression of up to 1500 characters.")
        _, program = _make_program(expression)
        key = (module, program)
        self._check(module, key)
        if key not in self.results:
            _, wanda = _make_program(WANDA_EXPRESSION)
            self.results[key] = self._measure_scores(module, self.default_rate, {"wanda": wanda, "candidate": program})
        return self.results[key]

    def probe_sensitivity(self, module, additional_rate=None):
        rate = self.default_rate if additional_rate is None else additional_rate
        if not math.isfinite(rate) or not 0.05 <= rate <= 0.75:
            raise ValueError("Additional rate must be between 0.05 and 0.75 of remaining weights.")
        key = (module, rate)
        self._check(module, key)
        if key not in self.results:
            self.results[key] = self._measure_scores(module, rate, {"d1": self.inputs["importance_source"]})
        return self.results[key]

    def probe_unstructured_damage(self, module, additional_rate=None):
        if additional_rate is not None and not math.isclose(additional_rate, self.default_rate, rel_tol=1e-6):
            raise ValueError("Use the fixed diagnosis rate of remaining weights. Omit additional_rate to use it.")
        return self.probe_sensitivity(module)

    def audit_module(self, module, scale):
        _, wanda = _make_program(WANDA_EXPRESSION)
        programs = {"wanda": wanda, "d1": self.inputs["importance_source"]}
        return self._measure_scores(module, self.default_rate, programs, scale=scale)

    @torch.inference_mode()
    def _measure_scores(self, module, rate, programs, *, scale=None):
        info = self.inputs["modules"][module]
        parent = self.observed.parent.keep(module) if info["parent_pruned"] else None
        cpu_weight = self.observed.weight(module)
        live = info["weight_count"] - info["parent_pruned"]
        count = round(rate * live)
        assignment = _assignment(module, info, count, "row_wise", parent)
        x, weight, energy, floor, tokens, windows = self._linear_inputs(module, cpu_weight)
        metadata = self._metadata(module, info)
        results, masks = {}, {}
        scaled_mask_matches = None
        for name, source in programs.items():
            scores = self._importance(module, cpu_weight, metadata, source)
            keep = keep_for_groups(scores, assignment, parent)
            if name == "d1" and scale is not None:
                scaled = scores.double().mul_(scale)
                scaled_mask_matches = bool(torch.isfinite(scaled).all()) and torch.equal(
                    keep_for_groups(scaled, assignment, parent), keep
                )
                del scaled
            del scores
            results[name] = _measure(x, weight, keep, energy, floor)
            if results[name]["actual_pruned"] != count + info["parent_pruned"]:
                raise ValueError(f"{module}: probe mask did not match its exact row budget.")
            if parent is not None and bool((keep & ~parent).any()):
                raise ValueError(f"{module}: probe reopened an already-pruned weight.")
            masks[name] = keep
        result = {"module": module, "requested_rate_of_remaining": rate, "newly_pruned": count,
                  "cumulative_rate": (count + info["parent_pruned"]) / info["weight_count"],
                  "tokens": tokens, "window_ids": windows, "methods": results}
        if scale is not None:
            result["scaled_d1_mask_matches"] = scaled_mask_matches
        if "candidate" in programs:
            a, b = results["wanda"], results["candidate"]
            result["lower_value"] = {
                metric: "tie" if a[metric] == b[metric] else "wanda" if a[metric] < b[metric] else "candidate"
                for metric in ("relative_squared_output_error", "channel_relative_error_p95", "channel_relative_error_p99")
            }
            result["mask_positions_differ"] = int((masks["wanda"] != masks["candidate"]).sum())
        return result
