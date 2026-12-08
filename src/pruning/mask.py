"""Construct deterministic keep masks from one candidate's P1 and P2 results."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Callable

import torch

from diagnosis.sensitivity import _file_sha256
from diagnosis.validator import _validate_groups

from .allocation import _load_candidate_inputs, _load_d1_score, _load_parent_masks
from .grouping import _allocated_modules


@torch.no_grad()
def construct_mask(
    importance: torch.Tensor,
    groups,
    group_budgets,
    current_mask: torch.Tensor | None = None,
    *,
    module: str = "weight",
    group_capacities: list[int] | None = None,
) -> torch.Tensor:
    """Return a CPU bool keep mask, breaking equal scores by row-major index."""
    if (
        not isinstance(importance, torch.Tensor) or importance.ndim != 2
        or not importance.numel() or importance.layout != torch.strided or importance.is_complex()
    ):
        raise ValueError(f"{module}: expected a nonempty real D1 score matrix.")
    scores = importance.detach().cpu()
    if not torch.isfinite(scores).all().item():
        raise ValueError(f"{module}: D1 scores must be finite.")
    if not isinstance(group_budgets, (list, tuple)) or any(type(count) is not int for count in group_budgets):
        raise ValueError(f"{module}: expected one integer budget per group.")

    parent = None
    if current_mask is not None:
        if (
            not isinstance(current_mask, torch.Tensor) or current_mask.dtype != torch.bool
            or current_mask.shape != scores.shape or current_mask.layout != torch.strided
        ):
            raise ValueError(f"{module}: the parent keep mask must be boolean and match the D1 matrix.")
        parent = current_mask.detach().cpu()
    parent_pruned = scores.numel() - int(parent.sum().item()) if parent is not None else 0
    plan = _validate_groups(
        (groups, group_budgets),
        {
            "name": module, "weight_shape": scores.shape, "parent_pruned": parent_pruned,
            "newly_pruned": sum(group_budgets),
        },
        parent,
    )
    capacities = plan["group_capacities"]
    if group_capacities is not None and capacities != group_capacities:
        raise ValueError(f"{module}: live group capacities differ from the P2 result.")

    mask = torch.ones(scores.shape, dtype=torch.bool) if parent is None else parent.contiguous().clone()
    flat_mask = mask.view(-1)
    flat_scores = None
    for i, (group, budget, capacity) in enumerate(zip(plan["groups"], plan["group_budgets"], capacities)):
        if budget == 0:
            continue
        if "slice" in group:
            r0, r1, c0, c1 = group["slice"]
            region = mask[r0:r1, c0:c1]
            if budget == capacity:
                region.fill_(False)
            else:
                values = scores[r0:r1, c0:c1].reshape(-1)
                if capacity == region.numel():
                    remove = torch.argsort(values, stable=True)[:budget]
                else:
                    live = torch.nonzero(region.reshape(-1), as_tuple=True)[0]
                    remove = live[torch.argsort(values[live], stable=True)[:budget]]
                columns = c1 - c0
                region[remove // columns, remove % columns] = False
            kept = int(region.sum().item())
        else:
            indices = torch.tensor(sorted(group["indices"]), dtype=torch.int64)
            if budget == capacity:
                remove = indices
            else:
                if flat_scores is None:
                    flat_scores = scores.reshape(-1)
                remove = indices[torch.argsort(flat_scores[indices], stable=True)[:budget]]
            flat_mask[remove] = False
            kept = int(flat_mask[indices].sum().item())
        if capacity - kept != budget:
            raise RuntimeError(f"{module} group {i}: mask does not meet its additional removal budget.")

    if parent is not None and (mask & ~parent).any().item():
        raise RuntimeError(f"{module}: the child mask restored a parent removal.")
    if mask.numel() - int(mask.sum().item()) != parent_pruned + sum(group_budgets):
        raise RuntimeError(f"{module}: the child mask does not meet its removal budget.")
    return mask


def run(
    grouping: dict[str, Any],
    allocation: dict[str, Any],
    diagnosis: dict[str, Any],
    load_importance: Callable[[str], torch.Tensor],
    output: Path,
    *,
    parent_masks: dict[str, torch.Tensor] | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate the candidate chain and publish its masks as one output bundle."""
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Choose a new output directory.")
    if grouping.get("candidate_id") != allocation.get("candidate_id"):
        raise ValueError("P2 and P1 must belong to the same candidate.")

    parent_masks = {} if parent_masks is None else parent_masks
    modules = _allocated_modules(allocation, diagnosis, parent_masks)
    if set(grouping["modules"]) != set(modules):
        raise ValueError("The P2 groups must match the modules allocated in P1.")
    keep_masks = {}
    report_modules = {}
    for name, info in modules.items():
        assigned = grouping["modules"][name]
        if list(assigned["weight_shape"]) != list(info["weight_shape"]) or any(
            assigned[key] != info[key] for key in ("parent_pruned", "target_pruned", "newly_pruned")
        ):
            raise ValueError(f"{name}: P2 metadata does not match the allocation from P1.")
        if sum(assigned["group_budgets"]) != info["newly_pruned"]:
            raise ValueError(f"{name}: group budgets disagree with P1's additional removal count.")
        scores = load_importance(name)
        if not isinstance(scores, torch.Tensor) or list(scores.shape) != list(info["weight_shape"]):
            raise ValueError(f"{name}: D1 score shape differs from the Linear's weight shape.")
        mask = construct_mask(
            scores, assigned["groups"], assigned["group_budgets"], parent_masks.get(name),
            module=name, group_capacities=assigned["group_capacities"],
        )
        pruned = mask.numel() - int(mask.sum().item())
        if pruned != info["target_pruned"]:
            raise RuntimeError(f"{name}: cumulative removal count disagrees with P1.")
        keep_masks[name] = mask
        report_modules[name] = {
            "weight_shape": list(mask.shape), "weight_count": mask.numel(),
            "parent_pruned": info["parent_pruned"], "pruned": pruned,
            "newly_pruned": pruned - info["parent_pruned"], "sparsity": pruned / mask.numel(),
        }
    pruned = sum(result["pruned"] for result in report_modules.values())
    if pruned != allocation["target_pruned"]:
        raise RuntimeError("The final mask does not match the P1 global removal budget.")
    mask_file = Path("masks") / "keep_masks.pt"
    report = {
        "candidate_id": grouping.get("candidate_id"),
        "total_weights": allocation["total_weights"],
        "target_pruned": allocation["target_pruned"],
        "pruned": pruned,
        "newly_pruned": sum(result["newly_pruned"] for result in report_modules.values()),
        "mask_file": mask_file.as_posix(),
        "modules": report_modules,
        "provenance": provenance or {},
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mask-", dir=output.parent) as temporary:
        bundle = Path(temporary) / "result"
        (bundle / mask_file).parent.mkdir(parents=True)
        torch.save(keep_masks, bundle / mask_file)
        (bundle / "mask_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        bundle.rename(output)
    return report


def _report_path(path: Path | str, filename: str) -> Path:
    path = Path(path).resolve(strict=True)
    return path / filename if path.is_dir() else path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grouping-result", type=Path, required=True, help="P2 directory or grouping_config.json")
    parser.add_argument("--allocation-result", type=Path, help="P1 report if its path is unavailable in P2")
    parser.add_argument("--diagnosis-result", type=Path, help="D2 directory if its path is unavailable in P2 or P1")
    parser.add_argument("--parent-masks", type=Path, help="Parent keep-mask bundle if its recorded path is unavailable")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0", help="Device for recalculating missing D1 scores")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory.")
    grouping_path = _report_path(args.grouping_result, "grouping_config.json")
    grouping_raw = grouping_path.read_bytes()
    grouping = json.loads(grouping_raw)
    p2_origin = grouping.get("provenance") or {}

    p1_source = args.allocation_result or p2_origin.get("allocation_result")
    if p1_source is None:
        parser.error("Supply --allocation-result for a P2 report without a recorded P1 path.")
    allocation_path = _report_path(p1_source, "allocation.json")
    allocation_raw = allocation_path.read_bytes()
    allocation_sha = hashlib.sha256(allocation_raw).hexdigest()
    if p2_origin.get("allocation_sha256", allocation_sha) != allocation_sha:
        raise ValueError("The P1 report used for P2 has changed.")
    allocation = json.loads(allocation_raw)
    p1_origin = allocation.get("provenance") or {}

    d2_source = args.diagnosis_result or p2_origin.get("diagnosis_result") or p1_origin.get("diagnosis_result")
    if d2_source is None:
        parser.error("Supply --diagnosis-result for a report without a recorded D2 path.")
    d2_directory = Path(d2_source).resolve(strict=True)
    diagnosis = json.loads((d2_directory / "report.json").read_text(encoding="utf-8"))
    diagnosis.setdefault("candidate_id", d2_directory.name)
    d2_origin = diagnosis["provenance"]

    mask_records = [record for origin in (p2_origin, p1_origin, d2_origin)
                    if (record := origin.get("parent_masks"))]
    mask_path = args.parent_masks or (Path(mask_records[0]["path"]) if mask_records else None)
    if mask_path is not None:
        mask_path = mask_path.resolve(strict=True)
        mask_sha = _file_sha256(mask_path)
        if any(mask_sha != record["sha256"] for record in mask_records):
            raise ValueError("The parent mask file differs from the mask used in diagnosis or programming.")
    parent_masks = _load_parent_masks(diagnosis, mask_path)

    score_records = d2_origin.get("d1_scores", {})
    if set(allocation["modules"]) <= set(score_records):
        def load_importance(name):
            return _load_d1_score(name, score_records[name])
    else:
        inputs = _load_candidate_inputs(
            d2_directory, allocation["requested_global_sparsity"], device=args.device,
            parent_counts={name: info["parent_pruned"] for name, info in allocation["modules"].items()},
            parent_mask_path=mask_path,
        )
        load_importance = inputs.scores.__getitem__
        del inputs

    provenance = {
        "grouping_result": str(grouping_path), "grouping_sha256": hashlib.sha256(grouping_raw).hexdigest(),
        "allocation_result": str(allocation_path), "allocation_sha256": allocation_sha,
        "diagnosis_result": str(d2_directory),
    }
    if mask_path is not None:
        provenance["parent_masks"] = {"path": str(mask_path), "sha256": mask_sha}
    report = run(
        grouping, allocation, diagnosis, load_importance, args.output_dir,
        parent_masks=parent_masks, provenance=provenance,
    )
    print(json.dumps({
        "output": str(args.output_dir.resolve()), "pruned": report["pruned"],
        "newly_pruned": report["newly_pruned"],
    }), flush=True)


if __name__ == "__main__":
    main()

