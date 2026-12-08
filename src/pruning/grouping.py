"""Continue a P1 candidate with model-authored comparison groups and budgets."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path
from textwrap import dedent, indent
from typing import Any

import torch

from diagnosis.importance import _generate, _unfence
from diagnosis.sensitivity import _file_sha256
from diagnosis.validator import run_program

from .allocation import (
    _build_budget,
    _load_candidate_inputs,
    _prepare_observations,
    _validate_counts,
    _write_module_snapshots,
)


_GROUPING_TEMPLATE = """def construct_groups(api, module, prune_count):
    info = api.structure(module)
    rows, cols = info["weight_shape"]
    parent_mask = api.parent_mask(module) if info["parent_pruned"] else None
<ALGORITHM>
    return groups, group_budgets
"""


_TASK = """Continue one candidate from its D1, D2 and P1 results. Decide how
live weights in each Linear compete and how many weights each group will prune.
The same program is called separately for each module. Use its properties and
observations to vary the design as needed.

Fill the algorithm block inside <grouping>...</grouping> and assign groups
and group_budgets. Give the reason for your design in <basis>...</basis>.
prune_count is the P1 additional removal count, after excluding removals
already in the parent. Each group must get one nonnegative integer budget,
within its live capacity. The budgets must sum to prune_count. Every live
weight must belong to exactly one group. With no live weights, return two
empty lists. A zero prune_count always permits zero budgets.

A group is either {"slice": [r0, r1, c0, c1]} for a half-open rectangle (only
parent keep positions belong to the group), or {"indices": [i, j, ...]} for
explicit live positions in row-major order, with index = row * cols + col.
A one-dimensional integer tensor can also hold the explicit indices.
parent_mask is a boolean keep mask, or None when all weights are live.

Optional code examples for groups:
    groups = [{"slice": [i, i + 1, 0, cols]} for i in range(rows)]
    groups = [{"slice": [0, rows, j, j + 1]} for j in range(cols)]
    groups = [{"slice": [0, rows, 0, cols]}]
For proportional budgets one option is to give each group
prune_count * live_capacity // total_live first, then distribute the remaining
counts by fractional remainder within the group capacities. Choose your own
grouping and budget logic.

You can read api.importance(module), api.sensitivity(module), api.structure(module),
api.parent_mask(module) and api.context(). For modules with has_observation,
api.weight(module), api.input(module), api.output(module) and api.token_mask(module)
give calibration data. Use supported Torch operations and Python loops.

Optionally ask a read-only question before submitting code. Use the zero-based
index from module_order and return a small factual result, for example:
<inspect module="0">
def inspect(api, module):
    scores = api.importance(module).float()
    return {"row_mean_min": scores.mean(dim=1).min().item(),
            "row_mean_max": scores.mean(dim=1).max().item()}
</inspect>
Use either an inspection or a submission in one reply. Cite any observation
IDs that informed your decision in <basis>.

Fixed function:
"""


def _allocated_modules(allocation, diagnosis, parent_masks):
    if allocation.get("candidate_id") != diagnosis.get("candidate_id"):
        raise ValueError("P1 and D2 must belong to the same candidate.")
    assigned = allocation["modules"]
    parent_counts = {name: info["parent_pruned"] for name, info in assigned.items()}
    modules, total, target = _build_budget(
        diagnosis, parent_counts, allocation["requested_global_sparsity"], parent_masks=parent_masks,
    )
    if total != allocation["total_weights"] or target != allocation["target_pruned"]:
        raise ValueError("The P1 global budget does not match the candidate's weights.")
    counts = {name: info["target_pruned"] for name, info in assigned.items()}
    _validate_counts(counts, modules, target)
    for name, info in modules.items():
        plan = assigned[name]
        additional = counts[name] - info["parent_pruned"]
        if plan["weight_count"] != info["weight_count"] or plan["newly_pruned"] != additional:
            raise ValueError(f"{name}: P1 sizes or additional removal count do not match.")
        if info["parent_pruned"] and not info["has_parent_mask"]:
            raise ValueError(f"{name}: supply the parent keep mask for its previously pruned weights.")
        info["newly_pruned"] = additional
        info["target_pruned"] = counts[name]
    return modules


def _submission(reply: str) -> tuple[str, str]:
    block = re.search(r"<grouping>([\s\S]*?)(?:</grouping>|(?=<basis>)|\Z)", reply, re.I)
    basis = re.search(r"<basis>([\s\S]*?)</basis>", reply, re.I)
    if block is None or basis is None or not basis.group(1).strip():
        raise ValueError("Submit a grouping block and describe the strategy in a basis block.")
    body = dedent(_unfence(block.group(1))).strip()
    if not body or re.match(r"def\s+construct_groups\s*\(", body):
        raise ValueError("Fill the algorithm block and assign groups and group_budgets.")
    return body, basis.group(1).strip()


def run_session(
    generate, allocation: dict[str, Any], diagnosis: dict[str, Any],
    scores: dict[str, torch.Tensor], output: Path,
    *, parent_masks: dict[str, torch.Tensor] | None = None,
    observations: dict[str, dict[str, Any]] | None = None,
    allocation_program: str | None = None, prior_messages=(),
    provenance: dict[str, Any] | None = None, turns: int = 5, max_inspections: int = 2,
) -> dict[str, Any]:
    """Generate and validate one candidate's groups without applying a mask."""
    output = Path(output).resolve()
    if output.exists() or turns < 1 or max_inspections < 0:
        raise ValueError("Choose a new output directory and a valid turn and inspection budget.")
    observations = {} if observations is None else observations
    if parent_masks is None:
        parent_masks = {
            name: data["parent_mask"] for name, data in observations.items()
            if data.get("parent_mask") is not None
        }
    modules = _allocated_modules(allocation, diagnosis, parent_masks)
    _prepare_observations(modules, scores, observations)
    module_order = list(modules)
    context = {
        "candidate_id": allocation.get("candidate_id"),
        "allocation_analysis": allocation["allocation_analysis"],
        "allocation_program": allocation_program,
        "d2_analysis": diagnosis.get("sensitivity_analysis", diagnosis.get("basis")),
        "d2_score_direction": diagnosis.get("score_direction", "higher_is_more_sensitive"),
        "module_order": module_order,
        "modules": modules,
        "max_inspections": max_inspections,
    }
    messages = [
        {"role": "system", "content": _TASK + _GROUPING_TEMPLATE},
        *[message for message in prior_messages if message["role"] in {"assistant", "user"}],
        {"role": "user", "content": json.dumps(context, ensure_ascii=False, allow_nan=False)},
    ]
    attempts = []
    inspections = []
    with tempfile.TemporaryDirectory(prefix="rsi-grouping-session-") as temporary:
        work = Path(temporary)
        snapshot = work / "grouping.pt"
        module_paths = _write_module_snapshots(work, modules, scores, observations, parent_masks)
        torch.save({
            "module_data": modules, "module_paths": module_paths, "allocation_context": context,
        }, snapshot)
        for turn in range(1, turns + 1):
            reply = generate(messages)
            inspect = re.fullmatch(r'<inspect\s+module="(\d+)">([\s\S]*?)</inspect>', reply.strip(), re.I)
            record = {"turn": turn, "action": "inspect" if inspect else "submit"}
            try:
                if inspect:
                    if len(inspections) >= max_inspections:
                        raise ValueError("The inspection budget is used. Submit the grouping block.")
                    index = int(inspect.group(1))
                    if index >= len(module_order):
                        raise ValueError("Choose a module index from module_order.")
                    name = module_order[index]
                    query = _unfence(inspect.group(2))
                    result = run_program(
                        query, "inspect", snapshot, work / f"turn-{turn}", inspection_module=name,
                    )
                    feedback = {
                        "observation_id": len(inspections) + 1, "module": name,
                        "observation": result["observation"],
                    }
                    inspections.append({**feedback, "query": query})
                    record["observation_id"] = feedback["observation_id"]
                else:
                    body, basis = _submission(reply)
                    code = _GROUPING_TEMPLATE.replace("<ALGORITHM>", indent(body, "    "))
                    results = run_program(
                        code, "construct_groups", snapshot, work / f"turn-{turn}", timeout=120,
                    )["modules"]
                    attempts.append({**record, "accepted": True})
                    break
            except (ValueError, SyntaxError) as error:
                feedback = {"error": str(error)[:1000]}
                record.update(feedback)
            attempts.append(record)
            if turn == turns - 1:
                feedback["next_action"] = "Submit the grouping block on the final turn."
            messages.extend([
                {"role": "assistant", "content": reply},
                {"role": "user", "content": json.dumps(feedback, ensure_ascii=False, allow_nan=False)},
            ])
        else:
            raise RuntimeError(f"No valid grouping was submitted in {turns} turns. Last feedback: {feedback}")

    report = {
        "candidate_id": allocation.get("candidate_id"),
        "grouping_analysis": basis,
        "inspections": inspections,
        "modules": {
            name: {
                "weight_shape": info["weight_shape"], "parent_pruned": info["parent_pruned"],
                "target_pruned": info["target_pruned"], "newly_pruned": info["newly_pruned"],
                **results[name],
            }
            for name, info in modules.items()
        },
        "provenance": provenance or {},
        "turns": attempts,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".grouping-", dir=output.parent) as temporary:
        bundle = Path(temporary) / "result"
        bundle.mkdir()
        (bundle / "construct_groups.py").write_text(code, encoding="utf-8")
        (bundle / "grouping_config.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        bundle.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocation-result", type=Path, required=True, help="P1 result directory or allocation.json")
    parser.add_argument("--diagnosis-result", type=Path, help="D2 directory, defaulting to the path recorded by P1")
    parser.add_argument("--parent-masks", type=Path, help="Parent keep masks if their location is unavailable from P1 or D2")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--max-inspections", type=int, default=2)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory.")
    p1_path = args.allocation_result.resolve(strict=True)
    if p1_path.is_dir():
        p1_path = p1_path / "allocation.json"
    raw = p1_path.read_bytes()
    allocation = json.loads(raw)
    origin = allocation.get("provenance") or {}
    directory = args.diagnosis_result or origin.get("diagnosis_result")
    if directory is None:
        parser.error("Supply --diagnosis-result for an allocation without a recorded D2 path.")
    directory = Path(directory).resolve(strict=True)
    mask_record = origin.get("parent_masks")
    mask_path = args.parent_masks or (Path(mask_record["path"]) if mask_record else None)
    if mask_record and _file_sha256(mask_path) != mask_record["sha256"]:
        raise ValueError("The parent mask file used for P1 has changed.")
    parent_counts = {name: info["parent_pruned"] for name, info in allocation["modules"].items()}
    inputs = _load_candidate_inputs(
        directory, allocation["requested_global_sparsity"], device=args.device,
        parent_counts=parent_counts, parent_mask_path=mask_path,
    )
    code_path = p1_path.with_name("allocate_sparsity.py")
    provenance = {
        "allocation_result": str(p1_path), "allocation_sha256": hashlib.sha256(raw).hexdigest(),
        "diagnosis_result": str(directory), "checkpoint": str(inputs.checkpoint),
    }
    if mask_path is not None:
        resolved_mask = mask_path.resolve(strict=True)
        provenance["parent_masks"] = {"path": str(resolved_mask), "sha256": _file_sha256(resolved_mask)}
    elif inputs.diagnosis["provenance"].get("parent_masks"):
        provenance["parent_masks"] = inputs.diagnosis["provenance"]["parent_masks"]
    report = run_session(
        lambda messages: _generate(inputs.model, inputs.tokenizer, messages, max_new_tokens=1400),
        allocation, inputs.diagnosis, inputs.scores, args.output_dir, parent_masks=inputs.parent_masks,
        observations=inputs.observations, turns=args.turns, max_inspections=args.max_inspections,
        allocation_program=code_path.read_text(encoding="utf-8") if code_path.is_file() else None,
        provenance=provenance,
    )
    print(json.dumps({"output": str(args.output_dir.resolve()), "modules": len(report["modules"])}), flush=True)


if __name__ == "__main__":
    main()

