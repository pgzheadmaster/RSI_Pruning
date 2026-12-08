"""Execute live pruning programs with lazy, read-only calibration inputs."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import sha256
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from diagnosis.importance_observed import _observations
from diagnosis.information import Information
from diagnosis.validator import (
    AllocationInformation, _compile_program, _evaluate_importance, _limit_worker_memory,
    _sensitivity_result, _tensor_function, _validate_groups,
)

from .allocation import _validate_counts
from .bounded_allocation import bounded_counts
from .mask import construct_mask
from .packed import PackedParent


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def checked_function(path, entry):
    return _tensor_function(_compile_program(Path(path).read_text(encoding="utf-8"), entry), entry)


def normalize_additional_proposals(proposed, modules, target):
    """Keep model proportions among unsaturated modules; restore the exact budget."""
    base = {name: row["parent_pruned"] for name, row in modules.items()}
    room = {name: row["weight_count"] - base[name] for name, row in modules.items()}
    wanted = target - sum(base.values())
    prefs = {name: Fraction(value) - base[name] for name, value in proposed.items()}
    active = {name: weight for name, weight in prefs.items() if weight > 0 and room[name] > 0}
    if not 0 <= wanted <= sum(room[name] for name in active):
        raise ValueError("Give positive proposals to enough live weights to cover the additional budget.")
    quota = dict.fromkeys(modules, Fraction(0))
    remain = wanted
    while active:
        scale = Fraction(remain) / sum(active.values())
        capped = [name for name, weight in active.items() if scale * weight >= room[name]]
        if not capped:
            quota.update({name: scale * weight for name, weight in active.items()})
            break
        for name in capped:
            quota[name] = Fraction(room[name])
            remain -= room[name]
            del active[name]
    additional = {name: int(value) for name, value in quota.items()}
    extra = wanted - sum(additional.values())
    ranked = sorted((name for name in modules if quota[name] > additional[name]),
                    key=lambda name: (additional[name] - quota[name], name))
    for name in ranked[:extra]:
        additional[name] += 1
    return {name: base[name] + value for name, value in additional.items()}


class FrozenInputs(AllocationInformation):
    def __init__(self, observed, config, stack):
        report, rows = _observations(observed)
        super().__init__({"module_data": config["modules"], "allocation_context": config["context"]})
        checkpoint = Path(report["checkpoint"]).resolve(strict=True)
        self.index = read_json(checkpoint / "model.safetensors.index.json")["weight_map"]
        files = {self.index[name + ".weight"] for name in rows}
        self.readers = {file: stack.enter_context(safe_open(checkpoint / file, framework="pt", device="cpu")) for file in sorted(files)}
        self.norms = torch.load(observed / "activation_channel_l2.pt", map_location="cpu", weights_only=True)
        extra_path = observed / "module_extra_stats.pt"
        self.extra_stats = torch.load(extra_path, map_location="cpu", weights_only=True) if extra_path.is_file() else {}
        self.rows = rows
        self.normalize_p1 = config.get("normalize_p1_proposals", False)
        self.d1 = checked_function(config["importance"], "importance") if config.get("importance") else None
        manifest = config.get("parent_mask_manifest")
        self.parent = PackedParent(manifest) if manifest else None

    def parent_mask(self, module):
        return self.parent.keep(module) if self.parent else None

    def structure(self, module):
        row = self.rows[module]
        extra = dict(self.extra_stats.get(module, {}))
        if "module_family" in extra and "component" in extra and "." not in str(extra["component"]):
            extra["short_component"] = extra["component"]
            extra["component"] = f"{extra['module_family']}.{extra['component']}"
        return {**row, **super().structure(module), **extra, "input_l2": self.norms[module]["input"], "output_l2": self.norms[module]["output"]}

    def weight(self, module, selection=None):
        key = module + ".weight"
        weight = self.readers[self.index[key]].get_tensor(key)
        if self.parent:
            weight = weight.masked_fill(~self.parent_mask(module), 0)
        if selection is not None:
            weight = weight[selection]
        return weight

    def observation(self, module):
        return {"module": module, "weight": self.weight(module), "metadata": self.structure(module),
                "parent_mask": self.parent_mask(module)}

    def round_counts(self, proposed):
        """Round the proposed cumulative counts without redistributing whole weights."""
        modules = self._module_data
        target = self._context["target_pruned"]
        if not isinstance(proposed, dict) or proposed.keys() != modules.keys():
            raise ValueError("Provide one proposed count per target module.")
        floors = {}
        fractions = {}
        for name, count in proposed.items():
            info = modules[name]
            if (type(count) not in (int, float) or not math.isfinite(count)
                    or not info["parent_pruned"] <= count <= info["weight_count"]):
                raise ValueError(f"{name}: proposed count is outside its cumulative pruning bounds.")
            base = math.floor(count)
            floors[name] = base
            if count > base:
                fractions[name] = count - base
        if self.normalize_p1:
            return normalize_additional_proposals(proposed, modules, target)
        extra = target - sum(floors.values())
        if not 0 <= extra <= len(fractions):
            raise ValueError(
                f"Proposed counts floor to {sum(floors.values())}, with {len(fractions)} available upward "
                f"roundings. The target is {target}. Use parent_pruned as a lower bound and weight_count as "
                "an upper bound for each proposed cumulative count."
            )
        order = sorted(fractions, key=fractions.__getitem__, reverse=True)
        for name in order[:extra]:
            floors[name] += 1
        return floors

    def importance(self, module):
        return _evaluate_importance(self.d1, self.observation(module))


def _d1(api, function):
    api.d1 = function
    results = {}
    for module in api.rows:
        scores = api.importance(module).float()
        low, high = scores.aminmax()
        std, mean = torch.std_mean(scores, correction=0)
        results[module] = {"shape": list(scores.shape), "mean": float(mean), "std": float(std),
                           "min": float(low), "max": float(high), "sample_2x8": scores[:2, :8].tolist()}
        del scores
    return {"scores": results}


def _d2(api, function, rates, *, damage_model=False, selected=None, multiplier=None):
    results, kind = {}, None
    for module in api.rows if selected is None else selected:
        snapshot = api.observation(module)
        importance = _evaluate_importance(api.d1, snapshot)
        snapshot["importance"] = importance if multiplier is None else importance.double().mul_(multiplier)
        snapshot["sensitivity_context"] = {**api.context(), "current_module": api._module_data[module]}
        if damage_model:
            rate = snapshot["sensitivity_context"]["reference_rate_of_remaining"]
            snapshot["trial_mask_factory"] = lambda: _trial_mask(
                module, snapshot["importance"], snapshot["parent_mask"], rate
            )
        result = _sensitivity_result(function(Information(snapshot), module, rates), rates, False)
        if damage_model and (result["score_kind"] != "scalar" or result["scores"] < 0):
            raise ValueError(f"{module}: return one finite nonnegative predicted damage at the fixed additional rate.")
        if kind is not None and result["score_kind"] != kind:
            raise ValueError(f"{module}: use the same scalar or curve output kind for all modules.")
        kind = result["score_kind"]
        results[module] = (result["scores"] if kind == "scalar" else
                           [{"sparsity": rate, "score": value} for rate, value in zip(rates, result["scores"], strict=True)])
        del snapshot
    return {"score_kind": kind, "scores": results, "rates": list(rates)}


def _p2(api, function, output, counts):
    target = output / "groups.jsonl"
    temporary = output / "groups.partial.jsonl"
    with temporary.open("w", encoding="utf-8", buffering=1) as stream:
        for module in api.rows:
            data = {**api._module_data[module], "newly_pruned": counts[module]}
            result = _validate_groups(function(api, module, counts[module]), data, None)
            stream.write(json.dumps({"module": module, **result}, allow_nan=False, separators=(",", ":")) + "\n")
    temporary.replace(target)
    return {"groups_file": str(target), "modules": len(counts), "target_pruned": sum(counts.values())}


def _proportional_counts(capacities, count):
    total = sum(capacities)
    if not 0 <= count <= total:
        raise ValueError("Cannot divide this P1 budget among the group capacities.")
    if total == 0:
        return [0] * len(capacities)
    parts = [divmod(count * capacity, total) for capacity in capacities]
    budgets = [part[0] for part in parts]
    order = sorted(range(len(parts)), key=lambda i: (-parts[i][1], i))
    for index in order[:count - sum(budgets)]:
        budgets[index] += 1
    return budgets


def _reference_groups(rows, cols):
    return [{"slice": [i, i + 1, 0, cols]} for i in range(rows)]


def _trial_mask(module, scores, parent, rate):
    rows, cols = scores.shape
    capacities = [cols] * rows if parent is None else parent.sum(dim=1).tolist()
    count = round(rate * sum(capacities))
    assignment = {"module": module, "groups": _reference_groups(rows, cols),
                  "group_budgets": _proportional_counts(capacities, count), "group_capacities": capacities}
    return keep_for_groups(scores, assignment, parent)


def _candidate_plan(api, function, output, counts, cap):
    path = output / "groups.jsonl"
    temporary = output / "groups.partial.jsonl"
    changed = []
    changed_weights = 0
    explicit_positions = 0
    with temporary.open("w", encoding="utf-8") as stream:
        for name in api.rows:
            info = api._module_data[name]
            rows, cols = info["weight_shape"]
            reference = _reference_groups(rows, cols)
            parent = api.parent_mask(name) if info["parent_pruned"] else None
            additional = counts[name] - info["parent_pruned"]
            groups = None if function is None else function(api, name, additional)
            if groups is None:
                groups = reference
                capacities = [cols] * rows if parent is None else parent.sum(dim=1).tolist()
            else:
                if not isinstance(groups, (list, tuple)):
                    raise ValueError(f"{name}: return a list of groups or None for the row-wise reference.")
                for group in groups:
                    if isinstance(group, dict) and "indices" in group:
                        positions = group["indices"]
                        if isinstance(positions, (torch.Tensor, list, tuple)):
                            explicit_positions += len(positions) if not isinstance(positions, torch.Tensor) else positions.numel()
                            if explicit_positions > 2_000_000:
                                raise ValueError("Too many explicit positions. Use compact slice groups for large matrices.")
                checked = _validate_groups((groups, [0] * len(groups)), {**info, "newly_pruned": 0}, parent)
                groups, capacities = checked["groups"], checked["group_capacities"]
            budgets = _proportional_counts(capacities, additional)
            if groups != reference:
                changed.append(name)
                changed_weights += info["weight_count"]
                if cap is not None and changed_weights > cap:
                    raise ValueError(f"C1 changes {changed_weights} weights by {name}; cap is {cap}. Return None for more modules.")
            assignment = {"module": name, "groups": groups, "group_budgets": budgets, "group_capacities": capacities}
            stream.write(json.dumps(assignment, allow_nan=False, separators=(",", ":")) + "\n")
    temporary.replace(path)
    return {"groups_file": str(path), "changed_modules": changed, "changed_weights": changed_weights,
            "changed_weight_cap": cap}


def _slab_mask(scores, groups, budgets, parent=None):
    rows, cols = scores.shape
    bounds = [group.get("slice") for group in groups]
    if bounds == [[0, rows, 0, cols]]:
        flat = scores.reshape(-1)
        budget = budgets[0]
        if parent is not None:
            live = parent.reshape(-1)
            flat = (flat if flat.is_floating_point() else flat.double()).masked_fill(~live, -torch.inf)
            budget += flat.numel() - int(live.sum())
        if budget == 0 or budget == flat.numel():
            return torch.full(scores.shape, budget == 0, dtype=torch.bool)
        threshold = torch.kthvalue(flat, budget).values
        keep = flat > threshold
        retain_ties = flat.numel() - budget - int(keep.sum())
        if retain_ties:
            ties = (flat == threshold).nonzero(as_tuple=True)[0]
            keep[ties[-retain_ties:]] = True
        return keep.reshape(rows, cols)
    # Same stable ordering and exact per-group counts as construct_mask.
    if len(bounds) == rows and all(b == [i, i + 1, 0, cols] for i, b in enumerate(bounds)):
        matrix, transpose = scores, False
    elif len(bounds) == cols and all(b == [0, rows, i, i + 1] for i, b in enumerate(bounds)):
        matrix, transpose = scores.T, True
    else:
        return None
    if parent is not None:
        live = parent.T if transpose else parent
        budgets = [budget + missing for budget, missing in zip(budgets, ((~live).sum(1)).tolist(), strict=True)]
        matrix = (matrix if matrix.is_floating_point() else matrix.double()).masked_fill(~live, -torch.inf)
    ranks = torch.arange(matrix.shape[1])[None, :]
    quotas = torch.as_tensor(budgets)[:, None]
    mask = torch.empty(matrix.shape, dtype=torch.bool)
    for start in range(0, matrix.shape[0], 256):
        block = matrix[start:start + 256]
        end = start + len(block)
        budget = budgets[start]
        if all(value == budget for value in budgets[start:end]):
            if budget in (0, block.shape[1]):
                mask[start:end].fill_(budget == 0)
            else:
                threshold = torch.kthvalue(block, budget, dim=1, keepdim=True).values
                below, tied = block < threshold, block == threshold
                prune_ties = budget - below.sum(dim=1, keepdim=True)
                # The stable rank removes the first ties in column order.
                mask[start:end] = ~(below | (tied & (tied.cumsum(1) <= prune_ties)))
        else:
            ordered = torch.argsort(block, dim=1, stable=True)
            mask[start:end].scatter_(1, ordered, ranks >= quotas[start:end])
    return mask.T.contiguous() if transpose else mask


def keep_for_groups(scores, assignment, parent=None):
    """Use the same stable mask selection for P2 trials and final P3."""
    keep = _slab_mask(scores, assignment["groups"], assignment["group_budgets"], parent)
    if keep is None:
        keep = construct_mask(scores, assignment["groups"], assignment["group_budgets"], parent,
                              module=assignment["module"], group_capacities=assignment["group_capacities"])
    return keep


def _p3(api, output, counts):
    entries = {}
    packed = output / "masks.bin"
    temporary = output / "masks.partial.bin"
    with packed.with_name("groups.jsonl").open(encoding="utf-8") as groups, temporary.open("wb") as stream:
        for line in groups:
            assignment = json.loads(line)
            name = assignment["module"]
            if name in entries:
                raise ValueError(f"Repeated P2 module {name}.")
            count = counts[name]
            scores = api.importance(name)
            keep = keep_for_groups(scores, assignment)
            actual = keep.numel() - int(keep.sum())
            if actual != count:
                raise ValueError(f"{name}: expected {count} removals, produced {actual}.")
            bits = np.packbits(keep.numpy().reshape(-1), bitorder="little")
            entries[name] = {"shape": list(keep.shape), "offset": stream.tell(), "bytes": int(bits.nbytes), "pruned": actual}
            stream.write(bits.tobytes())
            if len(entries) % 32 == 0:
                print(f"Packed masks {len(entries)}/{len(counts)}", flush=True)
            del scores, keep, bits
    if entries.keys() != counts.keys():
        raise ValueError("P3 did not cover all allocated modules.")
    temporary.replace(packed)
    return {"packed_masks": str(packed), "modules": entries, "pruned": sum(counts.values())}


def _candidate_masks(api, output, counts, variants=("c0", "c1", "c2")):
    folders = {key: output / key for key in variants}
    entries = {key: {} for key in variants}
    hashes = {key: sha256() for key in variants}
    with ExitStack() as stack:
        readers = {key: stack.enter_context((folder / "groups.jsonl").open()) for key, folder in folders.items()}
        streams = {key: stack.enter_context((folder / "masks.partial.bin").open("wb")) for key, folder in folders.items()}
        for index, name in enumerate(api.rows, 1):
            assignments = {key: json.loads(reader.readline()) for key, reader in readers.items()}
            scores = api.importance(name)
            parent = api.parent_mask(name) if api._module_data[name]["parent_pruned"] else None
            calculated = []
            for key, assignment in assignments.items():
                if assignment["module"] != name:
                    raise ValueError(f"{key}: plans must follow the same module order; expected {name}.")
                bits = next((bits for prior, bits in calculated if prior == assignment), None)
                if bits is None:
                    keep = keep_for_groups(scores, assignment, parent)
                    actual = keep.numel() - int(keep.sum())
                    if actual != counts[name]:
                        raise ValueError(f"{key}/{name}: expected {counts[name]} removals, got {actual}.")
                    if parent is not None and bool((keep & ~parent).any()):
                        raise ValueError(f"{key}/{name}: an existing zero was restored.")
                    bits = np.packbits(keep.numpy().reshape(-1), bitorder="little").tobytes()
                    calculated.append((assignment, bits))
                    del keep
                stream = streams[key]
                entries[key][name] = {"shape": list(scores.shape), "offset": stream.tell(),
                                      "bytes": len(bits), "pruned": counts[name]}
                stream.write(bits)
                hashes[key].update(bits)
            if index % 32 == 0:
                print(f"Packed candidate masks {index}/{len(counts)}", flush=True)
        if any(reader.readline() for reader in readers.values()):
            raise ValueError("Candidate plans contain unexpected modules.")
    result = {}
    for key, folder in folders.items():
        packed = folder / "masks.bin"
        (folder / "masks.partial.bin").replace(packed)
        result[key] = {"packed_masks": str(packed), "modules": entries[key], "pruned": sum(counts.values()),
                       "mask_sha256": hashes[key].hexdigest()}
        write_json(folder / "masks.json", result[key])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("d1", "d2", "p1", "p2", "p3", "candidate_plan", "candidate_masks"))
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec = read_json(args.config)
    torch.set_num_threads(4)
    with ExitStack() as stack, torch.inference_mode():
        api = FrozenInputs(Path(spec["observed"]), spec, stack)
        _limit_worker_memory()
        stage = args.stage
        if stage == "d1":
            result = _d1(api, checked_function(spec["program"], "importance"))
        elif stage == "d2":
            result = _d2(api, checked_function(spec["program"], "sensitivity"), tuple(spec["rates"]),
                         damage_model=spec.get("d2_damage_model", False),
                         selected=spec.get("d2_audit_modules"), multiplier=spec.get("d2_score_multiplier"))
        elif stage == "p1":
            fn = checked_function(spec["program"], "allocate_sparsity")
            proposal = fn(api, tuple(api.rows), spec["target_pruned"])
            allocation = {}
            if spec.get("bounded_priority"):
                counts, allocation = bounded_counts(proposal, spec["modules"], spec["target_pruned"],
                                                    spec["context"]["target_sparsity"])
            else:
                counts = proposal
            if not isinstance(counts, dict):
                raise ValueError("Return a dict containing an integer removal count for each module.")
            _validate_counts(counts, spec["modules"], spec["target_pruned"])
            result = {"counts": counts, "target_pruned": sum(counts.values()), **allocation}
            if api.normalize_p1:
                result["budget_recovery"] = "normalize_model_relative_additions_with_capacity_caps"
        elif stage == "p2":
            result = _p2(api, checked_function(spec["program"], "construct_groups"), args.output, spec["counts"])
        elif stage == "candidate_plan":
            fn = checked_function(spec["program"], "construct_groups") if spec.get("program") else None
            result = _candidate_plan(api, fn, args.output, spec["counts"], spec.get("change_cap"))
        elif stage == "candidate_masks":
            result = _candidate_masks(api, args.output, spec["counts"], tuple(spec.get("variants", ("c0", "c1", "c2"))))
        else:
            result = _p3(api, args.output, spec["counts"])
    write_json(args.output / ("masks.json" if args.stage == "p3" else "result.json"), result)


if __name__ == "__main__":
    main()
