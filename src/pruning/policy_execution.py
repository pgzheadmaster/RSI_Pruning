"""Run a checked unified policy with GPU-accelerated scoring/sorting and fast-path grouping."""

from __future__ import annotations

from contextlib import ExitStack
from hashlib import sha256 as new_sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from diagnosis.validator import _limit_worker_memory, _load_policy, _validate_groups

from .allocation import _validate_counts
from .benchmark_data import sha256
from .bounded_allocation import project_target_sparsities
from .live_programs import (
    FrozenInputs, _proportional_counts, keep_for_groups, read_json, write_json,
)


class PolicyInputs(FrozenInputs):
    """Expose copies of observations (optionally on CUDA) and the policy's score function."""

    def __init__(self, observed, config, stack, device="cpu"):
        super().__init__(observed, config, stack)
        self.device = torch.device(device)

    def weight(self, module, selection=None):
        key = module + ".weight"
        weight = self.readers[self.index[key]].get_tensor(key)
        if self.device.type == "cuda":
            weight = weight.to(device=self.device, non_blocking=False)
        if self.parent:
            weight = weight.masked_fill(~self.parent_mask(module), 0)
        elif self.device.type != "cuda":
            weight = weight.clone()
        if selection is not None:
            weight = weight[selection]
        return weight

    def parent_mask(self, module):
        mask = super().parent_mask(module)
        if mask is None:
            return None
        return mask.to(device=self.device) if self.device.type == "cuda" else mask

    def structure(self, module):
        info = super().structure(module)
        for key, value in list(info.items()):
            if isinstance(value, torch.Tensor):
                info[key] = value.to(device=self.device) if self.device.type == "cuda" else value.clone()
        return info

    def importance(self, module):
        scores = self.score_weights(self, module)
        shape = tuple(self._module_data[module]["weight_shape"])
        if (
            not isinstance(scores, torch.Tensor) or scores.shape != shape or scores.is_complex()
            or scores.dtype == torch.bool or not torch.isfinite(scores).all().item()
        ):
            raise ValueError(f"{module}: return a finite real score matrix with shape {shape}.")
        if scores.device != self.device:
            scores = scores.to(device=self.device)
        return scores


def _slab_mask_fast(scores: torch.Tensor, mode: str, budgets: list[int], parent: torch.Tensor | None = None) -> torch.Tensor:
    """Bit-exact equivalent of live_programs._slab_mask, running directly on scores.device (CUDA or CPU)."""
    rows, cols = scores.shape
    device = scores.device
    if mode == "global":
        flat = scores.reshape(-1)
        budget = budgets[0]
        if parent is not None:
            live = parent.reshape(-1)
            flat = (flat if flat.is_floating_point() else flat.double()).masked_fill(~live, -torch.inf)
            budget += flat.numel() - int(live.sum().item())
        if budget == 0 or budget == flat.numel():
            return torch.full(scores.shape, budget == 0, dtype=torch.bool, device=device)
        threshold = torch.kthvalue(flat, budget).values
        keep = flat > threshold
        retain_ties = flat.numel() - budget - int(keep.sum().item())
        if retain_ties:
            ties = (flat == threshold).nonzero(as_tuple=True)[0]
            keep[ties[-retain_ties:]] = True
        return keep.reshape(rows, cols)

    if mode == "rowwise":
        matrix, transpose = scores, False
    elif mode == "columnwise":
        matrix, transpose = scores.T.contiguous(), True
    else:
        raise ValueError(f"Unsupported fast mode {mode!r}")

    if parent is not None:
        live = parent.T.contiguous() if transpose else parent
        missing = (~live).sum(dim=1).tolist()
        budgets = [b + m for b, m in zip(budgets, missing, strict=True)]
        matrix = (matrix if matrix.is_floating_point() else matrix.double()).masked_fill(~live, -torch.inf)

    n_rows, n_cols = matrix.shape
    mask = torch.empty((n_rows, n_cols), dtype=torch.bool, device=device)
    chunk = 1024 if device.type == "cuda" else 256
    ranks = None
    quotas_all = None

    for start in range(0, n_rows, chunk):
        block = matrix[start:start + chunk]
        end = start + block.shape[0]
        b0 = budgets[start]
        if all(v == b0 for v in budgets[start:end]):
            if b0 == 0 or b0 == n_cols:
                mask[start:end].fill_(b0 == 0)
            else:
                threshold = torch.kthvalue(block, b0, dim=1, keepdim=True).values
                below = block < threshold
                tied = block == threshold
                prune_ties = b0 - below.sum(dim=1, keepdim=True)
                mask[start:end] = ~(below | (tied & (tied.cumsum(1) <= prune_ties)))
        else:
            if ranks is None:
                ranks = torch.arange(n_cols, device=device)[None, :]
                quotas_all = torch.tensor(budgets, dtype=torch.long, device=device)[:, None]
            ordered = torch.argsort(block, dim=1, stable=True)
            mask[start:end].scatter_(1, ordered, ranks >= quotas_all[start:end])

    return mask.T.contiguous() if transpose else mask


def run(config, output, device="cpu"):
    start = perf_counter()
    code = Path(config["policy"])
    source = code.read_text(encoding="utf-8")
    candidate_dir = output / "candidate"
    candidate_dir.mkdir(exist_ok=True)
    rate = config["context"]["target_sparsity"]
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)

    with torch.inference_mode(), ExitStack() as stack:
        api = PolicyInputs(Path(config["observed"]), config, stack, device=dev)
        if dev.type == "cpu":
            _limit_worker_memory()
        policy = _load_policy(source)
        api.score_weights = policy["score_weights"]
        loaded = perf_counter()

        proposals = policy["allocate_sparsity"](api, tuple(api.rows), rate)
        counts, allocation = project_target_sparsities(
            proposals, config["modules"], config["target_pruned"], config["bounds"]
        )
        _validate_counts(counts, config["modules"], config["target_pruned"])
        allocated = perf_counter()

        # Plan grouping with zero-overhead fast path for standard modes
        plans = {}
        changed_modules = []
        changed_weights = 0
        explicit_positions = 0
        for name in api.rows:
            info = config["modules"][name]
            rows, cols = info["weight_shape"]
            additional = counts[name] - info["parent_pruned"]
            value = policy["get_grouping"](api, name)
            if isinstance(value, str):
                if value not in ("rowwise", "columnwise", "global"):
                    raise ValueError(f"{name}: unknown grouping {value!r}.")
                parent_cpu = FrozenInputs.parent_mask(api, name) if info["parent_pruned"] else None
                if value == "rowwise":
                    capacities = [cols] * rows if parent_cpu is None else parent_cpu.sum(dim=1).tolist()
                elif value == "columnwise":
                    capacities = [rows] * cols if parent_cpu is None else parent_cpu.sum(dim=0).tolist()
                else:
                    capacities = [rows * cols - info["parent_pruned"]]
                budgets = _proportional_counts(capacities, additional)
                plans[name] = {"mode": value, "group_budgets": budgets}
                if value != "rowwise":
                    changed_modules.append(name)
                    changed_weights += info["weight_count"]
            else:
                if not isinstance(value, (list, tuple)):
                    raise ValueError(f"{name}: return 'rowwise', 'columnwise', 'global', or a list of slice/indices groups.")
                for group in value:
                    if isinstance(group, dict) and "indices" in group:
                        pos = group["indices"]
                        if isinstance(pos, (torch.Tensor, list, tuple)):
                            explicit_positions += len(pos) if not isinstance(pos, torch.Tensor) else pos.numel()
                            if explicit_positions > 2_000_000:
                                raise ValueError("Too many explicit positions. Use compact slice groups.")
                parent_cpu = FrozenInputs.parent_mask(api, name) if info["parent_pruned"] else None
                checked = _validate_groups((value, [0] * len(value)), {**info, "newly_pruned": 0}, parent_cpu)
                budgets = _proportional_counts(checked["group_capacities"], additional)
                plans[name] = {
                    "mode": "custom",
                    "assignment": {
                        "module": name, "groups": checked["groups"],
                        "group_budgets": budgets, "group_capacities": checked["group_capacities"],
                    },
                }
                changed_modules.append(name)
                changed_weights += info["weight_count"]
        planned = perf_counter()

        # Score, sort, validate monotonicity/budget, and pack bitmask
        entries = {}
        digest = new_sha256()
        partial = candidate_dir / "masks.partial.bin"
        packed_path = candidate_dir / "masks.bin"
        with partial.open("wb") as stream:
            for index, name in enumerate(api.rows, 1):
                scores = api.importance(name)
                has_parent = bool(config["modules"][name]["parent_pruned"])
                parent_dev = api.parent_mask(name) if has_parent else None
                plan = plans[name]
                if plan["mode"] in ("rowwise", "columnwise", "global"):
                    keep_dev = _slab_mask_fast(scores, plan["mode"], plan["group_budgets"], parent_dev)
                    keep_cpu = keep_dev.cpu()
                    parent_cpu = parent_dev.cpu() if parent_dev is not None else None
                    del keep_dev
                else:
                    parent_cpu = parent_dev.cpu() if parent_dev is not None else None
                    keep_cpu = keep_for_groups(scores.cpu(), plan["assignment"], parent_cpu)

                actual = keep_cpu.numel() - int(keep_cpu.sum().item())
                if actual != counts[name]:
                    raise ValueError(f"{name}: expected {counts[name]} removals, got {actual}.")
                if parent_cpu is not None and bool((keep_cpu & ~parent_cpu).any()):
                    raise ValueError(f"{name}: an existing zero was restored.")
                bits = np.packbits(keep_cpu.numpy().reshape(-1), bitorder="little").tobytes()
                entries[name] = {
                    "shape": list(scores.shape), "offset": stream.tell(),
                    "bytes": len(bits), "pruned": counts[name],
                }
                stream.write(bits)
                digest.update(bits)
                del scores, keep_cpu, parent_dev, parent_cpu, bits
                if index % 64 == 0:
                    print(f"Packed candidate masks {index}/{len(counts)}", flush=True)
        partial.replace(packed_path)
        mask_sha = digest.hexdigest()
        write_json(candidate_dir / "masks.json", {
            "packed_masks": str(packed_path), "modules": entries,
            "pruned": sum(counts.values()), "mask_sha256": mask_sha,
        })
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        packed = perf_counter()

    write_json(output / "execution.json", {
        "policy": str(code), "policy_sha256": sha256(code),
        "parent_mask_sha256": api.parent.digest if api.parent else None,
        "mask_manifest": str(candidate_dir / "masks.json"), "mask_sha256": mask_sha,
        "device": str(dev),
        "groups": {
            "changed_modules": changed_modules, "changed_weights": changed_weights,
            "changed_weight_cap": None,
        },
        "counts": counts, "target_pruned": config["target_pruned"], **allocation,
        "worker_seconds": {
            "load_and_compile": loaded - start,
            "allocate_and_project": allocated - loaded,
            "group_plan": planned - allocated,
            "score_sort_and_pack": packed - planned,
        },
    })


if __name__ == "__main__":
    torch.set_num_threads(4)
    config_path = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    dev_arg = sys.argv[3] if len(sys.argv) > 3 else ("cuda:0" if torch.cuda.is_available() else "cpu")
    run(read_json(config_path), output_dir, device=dev_arg)
