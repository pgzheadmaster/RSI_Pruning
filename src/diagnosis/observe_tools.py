"""Read-only tools over a frozen model and a completed C4 observation."""

from __future__ import annotations

import ast
import inspect as python_inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent, indent

import torch
from torch import nn

from observe.activations import read_activations
from observe.weights import read_weight
from pruning.benchmark_data import sha256
from pruning.packed import PackedParent

from .validator import _compile_program, run_program


_MAX_WINDOWS = 2
_MAX_SNAPSHOT_BYTES = 256 * 1024**2


def _records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _inspection_program(source, *, replay_activations, has_importance=False, has_budget=False):
    source = dedent(source).strip()
    tree = ast.parse(source)
    if any(isinstance(node, ast.FunctionDef) and node.name == "inspect" for node in tree.body):
        return source
    if not tree.body:
        raise ValueError("Supply tensor statements ending in a return value.")
    last = tree.body[-1]
    if isinstance(last, ast.Expr):
        value = last.value
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "print":
            raise ValueError("Return a number or a small dict of values. The inspection tool does not use print.")
        tree.body[-1] = ast.copy_location(ast.Return(value=value), last)
    prelude = ('    W = api.weight(module)\n    module_info = api.structure(module)\n'
               '    input_l2 = module_info["input_l2"]\n    output_l2 = module_info["output_l2"]\n')
    if has_importance:
        prelude += '    S = api.importance(module)\n'
    if has_budget:
        prelude += '    prune_count = module_info["prune_count"]\n'
    if replay_activations:
        prelude += '    X = api.input(module)\n    Y = api.output(module)\n'
    return "def inspect(api, module):\n" + prelude + indent(ast.unparse(tree), "    ") + "\n"


def _observations(root):
    report = json.loads((root / "observe_report.json").read_text(encoding="utf-8"))
    logs = root / "logs"
    layers = {row["block_index"]: row["layer_type"] for row in _records(logs / "observe.structure.jsonl")[1:]}
    activation = {row["module"]: row for row in _records(logs / "observe.activations.jsonl")}
    weights = _records(logs / "observe.weights.jsonl")
    if len(weights) != report["observed_linears"] or {row["module"] for row in weights} != activation.keys():
        raise ValueError("Weights and activations must cover the same observed linears.")
    rows = {}
    for weight in weights:
        name = weight["module"]
        act = activation[name]
        if act["valid_tokens"] != report["valid_tokens_per_linear"]:
            raise ValueError(f"Incomplete calibration coverage for {name}.")
        rows[name] = {
            "name": name, "block_index": weight["block_index"], "layer_type": layers[weight["block_index"]],
            "weight_shape": weight["shape"], "weight_sample": weight["sample_2x8"],
            "valid_tokens": act["valid_tokens"],
            "input_l2_summary": act["input_channel_l2"], "output_l2_summary": act["output_channel_l2"],
        }
    return report, rows


def _tool(fn, description, properties, required=()):
    return {
        "type": "function",
        "function": {
            "name": fn.__name__, "description": description,
            "parameters": {
                "type": "object", "properties": properties, "required": list(required),
                "additionalProperties": False,
            },
        },
    }, fn


class ObservationTools:
    """Expose bounded observations from one calibration run to an editor session."""

    def __init__(self, model: nn.Module, observed: Path, work: Path):
        self._model = model
        self.observed = Path(observed).resolve(strict=True)
        self._work = Path(work)
        self._work.mkdir(parents=True, exist_ok=True)
        self.report, self.rows = _observations(self.observed)
        manifest = self.report.get("parent_mask_manifest")
        self.parent = PackedParent(manifest) if manifest else None
        if self.parent:
            for name, row in self.rows.items():
                row["parent_pruned"] = self.parent.modules[name]["pruned"]
        self.norms = torch.load(self.observed / "activation_channel_l2.pt", map_location="cpu", weights_only=True)
        extra_path = self.observed / "module_extra_stats.pt"
        self.extra_stats = torch.load(extra_path, map_location="cpu", weights_only=True) if extra_path.is_file() else {}
        for name, extra in self.extra_stats.items():
            if name in self.rows:
                for k, v in extra.items():
                    if not isinstance(v, torch.Tensor):
                        self.rows[name][k] = v
        calibration = _records(self.observed / "logs" / "observe.calibration.jsonl")[0]
        token_path = self.observed / "calibration_input_ids.pt"
        self.calibration_sha256 = sha256(token_path)
        if calibration["token_file_sha256"] != self.calibration_sha256:
            raise ValueError("Calibration token IDs differ from the recorded observation.")
        self.calibration_ids = torch.load(token_path, map_location="cpu", weights_only=True)
        if self.calibration_ids.shape != (self.report["samples"], self.report["sequence_length"]):
            raise ValueError("Calibration token dimensions do not match the observation report.")
        if self.calibration_ids.dtype != torch.long:
            raise ValueError("Calibration token IDs must use torch.long.")
        if set(self.norms) != set(self.rows):
            raise ValueError("Channel norms do not cover the observed linears.")
        for name, row in self.rows.items():
            out_features, in_features = row["weight_shape"]
            if self.norms[name]["input"].shape != (in_features,) or self.norms[name]["output"].shape != (out_features,):
                raise ValueError(f"Activation channels do not align with {name}.")

    def tools(self, *, grouping_inputs=None):
        module = {"type": "string", "description": "Exact observed Linear module name. Use list_modules to find names."}
        channel_list = {"type": "array", "items": {"type": "integer"}, "maxItems": 12}

        def inspect(module, code, window_ids=None):
            return self.inspect(module, code, window_ids, grouping_inputs=grouping_inputs)

        grouping_help = ""
        if grouping_inputs is not None:
            grouping_help = (
                " S is the complete D1 score tensor for this module; use api.importance(module) in an explicit function. "
                "Example: return {'row_mean_std': S.mean(dim=1).std().item(), "
                "'column_mean_std': S.mean(dim=0).std().item()}."
            )
        if grouping_inputs is not None and "counts" in grouping_inputs:
            grouping_help += (
                " "
                "prune_count (P1's exact removal budget) is available in snippets and in module_info, "
                "which also contains parent_pruned (0 for a dense parent) and sensitivity. "
                "Use compare_grouping directly to measure a trial's actual sparsity and error."
            )
        if grouping_inputs is not None and "d2_trial_rate" in grouping_inputs:
            grouping_help += (
                " Use api.parent_mask(module) for the current boolean keep mask and api.trial_mask(module) "
                "for the exact D2 temporary row-wise keep mask. Both are available without replaying extra windows."
            )
        return {
            "list_modules": _tool(
                self.list_modules, "List observed Linears with optional block and name filters.",
                {"block_index": {"type": "integer"}, "name_contains": {"type": "string"},
                 "offset": {"type": "integer", "minimum": 0},
                 "limit": {"type": "integer", "minimum": 1, "maximum": 12}},
            ),
            "get_module_stats": _tool(
                self.get_module_stats, "Read weight samples and full-C4 input/output channel L2 summaries or channel values.",
                {"module": module, "input_channels": channel_list, "output_channels": channel_list}, ("module",),
            ),
            "summarize_all_modules": _tool(
                self.summarize_all_modules,
                "Summarize all 248 modules grouped by family/component and return the top/bottom modules ranked by a scalar metric "
                "(e.g. wanda_50_recon_rel_err, wanda_outlier_ratio_5x, wanda_outlier_ratio_10x, input_cv, output_cv, weight_std).",
                {"sort_by": {"type": "string"}, "top_k": {"type": "integer", "minimum": 1, "maximum": 5}},
            ),
            "inspect": _tool(
                inspect,
                "Run a bounded CPU tensor calculation on one Linear. Supply Python statements ending in a return "
                "value, e.g. return {'mean_abs': W.float().abs().mean().item()}. W, input_l2 and output_l2 are "
                "preloaded for statements. An explicit def inspect(api, module) function is also accepted. "
                "Return a small value or dict. With window_ids, X and Y hold replayed activations." + grouping_help,
                {"module": module, "code": {"type": "string", "maxLength": 4000},
                 "window_ids": {"type": "array", "items": {"type": "integer"}, "maxItems": _MAX_WINDOWS}},
                ("module", "code"),
            ),
        }

    def _row(self, module):
        if not isinstance(module, str) or module not in self.rows:
            raise ValueError(f"Unknown observed Linear {module!r}. Use list_modules to find names.")
        return self.rows[module]

    def summarize_all_modules(self, sort_by="wanda_50_recon_rel_err", top_k=4):
        allowed = (
            "wanda_50_recon_rel_err", "wanda_outlier_ratio_5x", "wanda_outlier_ratio_10x",
            "input_cv", "output_cv", "input_max_over_mean", "weight_abs_mean", "weight_std",
        )
        if sort_by not in allowed:
            raise ValueError(f"sort_by must be one of {allowed}.")
        k = max(1, min(12, int(top_k)))
        total_w = sum(int(r["weight_shape"][0]) * int(r["weight_shape"][1]) for r in self.rows.values())
        by_family = {}
        by_component = {}
        ranked = []
        for name, r in self.rows.items():
            w_cnt = int(r["weight_shape"][0]) * int(r["weight_shape"][1])
            fam = r.get("module_family", r.get("layer_type", "unknown"))
            raw_comp = str(r.get('component', name.split('.')[-1]))
            comp = raw_comp if '.' in raw_comp else f"{fam}.{raw_comp}"
            val = float(r.get(sort_by, 0.0))
            err = float(r.get("wanda_50_recon_rel_err", 0.0))
            out5 = float(r.get("wanda_outlier_ratio_5x", 0.0))
            ranked.append((val, name, r["block_index"], comp, w_cnt / total_w, err, out5))
            for bucket, key in ((by_family, fam), (by_component, comp)):
                entry = bucket.setdefault(key, {"count": 0, "weight_share": 0.0, "err_sum": 0.0, "out5_sum": 0.0, "cv_sum": 0.0})
                entry["count"] += 1
                entry["weight_share"] += w_cnt / total_w
                entry["err_sum"] += err
                entry["out5_sum"] += out5
                entry["cv_sum"] += float(r.get("input_cv", 0.0))
        def _fmt(bucket):
            out = {}
            for key, e in sorted(bucket.items()):
                c = e["count"]
                out[key] = {
                    "count": c,
                    "weight_share": round(e["weight_share"], 4),
                    "avg_wanda50_recon_err": round(e["err_sum"] / c, 5),
                    "avg_outlier_5x": round(e["out5_sum"] / c, 6),
                    "avg_input_cv": round(e["cv_sum"] / c, 4),
                }
            return out
        ranked.sort(key=lambda x: x[0], reverse=True)
        def _row_dict(x):
            short = x[1].replace("model.language_model.layers.", "L")
            return {
                "mod": short, "comp": x[3],
                "w_share": round(x[4], 4), sort_by: round(x[0], 5),
                "recon_err": round(x[5], 4), "out5x": round(x[6], 5),
            }
        return {
            "total_modules": len(self.rows),
            "sort_by": sort_by,
            "by_family": _fmt(by_family),
            "by_component": _fmt(by_component),
            "highest": [_row_dict(x) for x in ranked[:k]],
            "lowest": [_row_dict(x) for x in ranked[-k:]],
        }

    def list_modules(self, block_index=None, name_contains=None, offset=0, limit=8):
        if block_index is not None and (type(block_index) is not int or not 0 <= block_index < self.report["block_count"]):
            raise ValueError("block_index must reference an observed block.")
        if name_contains is not None and not isinstance(name_contains, str):
            raise ValueError("name_contains must be a string.")
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 12:
            raise ValueError("Choose a nonnegative offset and a limit between 1 and 12.")
        matching = [
            {"name": name, "block_index": row["block_index"], "weight_shape": row["weight_shape"]}
            for name, row in self.rows.items()
            if (block_index is None or row["block_index"] == block_index)
            and (name_contains is None or name_contains in name)
        ]
        return {"modules": matching[offset:offset + limit], "total": len(matching), "offset": offset}

    def get_module_stats(self, module, input_channels=None, output_channels=None):
        result = dict(self._row(module))
        for side, channels in (("input", input_channels), ("output", output_channels)):
            values = self.norms[module][side]
            if channels is None:
                channels = values.topk(min(4, values.numel())).indices.tolist()
            if not isinstance(channels, list) or len(channels) > 12 or any(
                type(index) is not int or not 0 <= index < values.numel() for index in channels
            ):
                raise ValueError(f"Choose up to 12 valid {side} channels.")
            result[f"{side}_channel_l2"] = [{"channel": index, "l2": float(values[index])} for index in channels]
        return result

    def weight(self, module):
        row = self._row(module)
        linear = self._model.get_submodule(module)
        if not isinstance(linear, nn.Linear) or list(linear.weight.shape) != row["weight_shape"]:
            raise ValueError(f"Live Linear does not match {module} in the observation report.")
        preview = read_weight(self._model, module, selection=(slice(0, 2), slice(0, 8))).float()
        if not torch.equal(preview, torch.tensor(row["weight_sample"], dtype=torch.float32)):
            raise ValueError(f"Live weights differ from the recorded sample for {module}.")
        return read_weight(self._model, module)

    def _windows(self, window_ids):
        if window_ids is None:
            return []
        if not isinstance(window_ids, (list, tuple)) or len(window_ids) > _MAX_WINDOWS or any(
            type(index) is not int or not 0 <= index < self.report["samples"] for index in window_ids
        ) or len(set(window_ids)) != len(window_ids):
            raise ValueError(f"Choose up to {_MAX_WINDOWS} distinct window indices from 0 to {self.report['samples'] - 1}.")
        return list(window_ids)

    def snapshot(self, module, window_ids=None):
        """Build one CPU worker snapshot, replaying raw activations when requested."""
        row = self._row(module)
        windows = self._windows(window_ids)
        ids = self.calibration_ids[windows]
        out_features, in_features = row["weight_shape"]
        linear = self._model.get_submodule(module)
        max_weight_bytes = out_features * in_features * linear.weight.element_size()
        max_activation_bytes = ids.numel() * (out_features + in_features) * 4
        if max_weight_bytes + max_activation_bytes > _MAX_SNAPSHOT_BYTES:
            raise ValueError("This observation is too large for one inspection. Choose fewer C4 windows.")
        weight = self.weight(module)
        captures = []
        if windows:
            batch = {"input_ids": ids, "use_cache": False}
            if "logits_to_keep" in python_inspect.signature(self._model.forward).parameters:
                batch["logits_to_keep"] = 1
            captures = read_activations(self._model, batch, module)[module]
            if len(captures) != 1:
                raise ValueError(f"Expected one activation capture for {module}, got {len(captures)}.")
            if captures[0]["input"].shape != (*ids.shape, in_features) or captures[0]["output"].shape != (*ids.shape, out_features):
                raise ValueError(f"Replayed activation dimensions differ from {module} and the selected windows.")
        snapshot = {
            "module": module, "weight": weight, "captures": captures,
            "token_mask": torch.ones_like(ids, dtype=torch.bool),
            "metadata": {
                **row, **self.extra_stats.get(module, {}), "input_l2": self.norms[module]["input"], "output_l2": self.norms[module]["output"],
                "window_ids": windows, "replayed_tokens": ids.numel(),
            },
        }
        if self.parent:
            snapshot["parent_mask"] = self.parent.keep(module)
        return snapshot

    def inspect(self, module, code, window_ids=None, *, grouping_inputs=None):
        windows = self._windows(window_ids)
        if not isinstance(code, str) or len(code) > 4000:
            raise ValueError("Provide an inspection program of up to 4000 characters.")
        has_budget = grouping_inputs is not None and "counts" in grouping_inputs
        code = _inspection_program(code, replay_activations=bool(windows), has_importance=grouping_inputs is not None,
                                   has_budget=has_budget)
        _compile_program(code, "inspect")
        if not windows and any(
            isinstance(node, ast.Attribute) and node.attr in {"input", "output"}
            for node in ast.walk(ast.parse(code))
        ):
            raise ValueError("Specify window_ids to inspect raw input or output activations.")
        with TemporaryDirectory(dir=self._work, prefix="inspect-") as temp:
            temp = Path(temp)
            snapshot = self.snapshot(module, windows)
            if grouping_inputs is not None:
                shared = grouping_inputs["modules"][module]
                metadata = snapshot["metadata"]
                snapshot["importance_source"] = grouping_inputs["importance_source"]
                snapshot["importance_metadata"] = {
                    **self.rows[module], **shared,
                    "input_l2": metadata["input_l2"], "output_l2": metadata["output_l2"],
                }
                snapshot["metadata"] = {**metadata, **shared}
                if has_budget:
                    snapshot["metadata"]["prune_count"] = grouping_inputs["counts"][module]
                if "d2_trial_rate" in grouping_inputs:
                    snapshot["d2_trial_rate"] = grouping_inputs["d2_trial_rate"]
                    snapshot["sensitivity_context"] = {
                        "reference_rate_of_remaining": snapshot["d2_trial_rate"], "current_module": shared,
                    }
            path = temp / "observation.pt"
            torch.save(snapshot, path)
            del snapshot
            result = run_program(code, "inspect", path, temp / "job")
        return {"module": module, "window_ids": windows, "tokens": len(windows) * self.report["sequence_length"], **result}
