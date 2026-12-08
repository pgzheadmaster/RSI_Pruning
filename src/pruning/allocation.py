"""Continue one diagnosis candidate to produce cumulative pruning budgets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import tempfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from textwrap import dedent, indent
from typing import Any

import torch

from diagnosis.importance import _generate
from diagnosis.information import capture_modules
from diagnosis.sensitivity import _file_sha256
from diagnosis.validator import run_program


_ALLOCATION_TEMPLATE = """def allocate_sparsity(api, modules, target_pruned):
    module_info = {name: api.structure(name) for name in modules}
    weight_counts = {name: module_info[name]["weight_count"] for name in modules}
    parent_counts = {name: module_info[name]["parent_pruned"] for name in modules}
    sensitivity = {name: api.sensitivity(name) for name in modules}
    context = api.context()
    target_sparsity = context["target_sparsity"]
    pruning_history = context["pruning_history"]
<ALGORITHM>
    return allocation
"""


_TASK = """Continue this candidate from its D1 and D2 results. Design how each
Linear receives its allocation. Choose the evidence, mathematical mapping,
and any protection rules yourself.

Fill the algorithm block below. Submit your statements inside <allocation>
and </allocation> and assign the answer to allocation. This must be a dict of
every module name to one integer cumulative removal count. Each count must be
within the module's parent count and weight count. Make the sum exactly
target_pruned, including any rounding remainder. In <basis>...</basis>, explain
the allocation strategy. Python loops, dicts, lists, and Torch are available.

Use module_info for names, types, shapes, capacities, and parent sparsities.
sensitivity contains D2 scalars or curves with sparsity and score. Older
curves use estimated_error with optional measured_error. The D2 interpretation
is in context. api.importance(name) reads the D1 score tensor on demand.
api.parent_mask(name) reads the existing keep mask if supplied. Where
module_info[name]["has_observation"] is true, api.weight(name), api.input(name),
api.output(name), and api.token_mask(name) expose calibration observations.
pruning_history contains previous pruning feedback when available.

Optional reference formulas.
Let d[name] be the D2 scalar or the curve score at the point closest to
target_sparsity. Normalize d across modules as
z[name] = (d[name] - min(d.values())) / (max(d.values()) - min(d.values())).
If all d values are equal, use z[name] = 0.5. Larger z means more sensitive.
Use alpha = 0.2 as an example adjustment strength.

Proposed cumulative rates:
- Uniform:   p[name] = target_sparsity
- Linear:    p[name] = target_sparsity + alpha * (0.5 - z[name])
- Quadratic: p[name] = target_sparsity + alpha * (0.25 - z[name] ** 2)

To turn any proposal into integer counts, one option is to compute
q[name] = min(weight_counts[name],
              max(parent_counts[name], weight_counts[name] * (p[name] + offset))).
Choose a common offset by bisection so sum(q.values()) matches target_pruned.
Floor each q[name], then assign the remaining counts in descending order of
fractional remainder among modules that still have room. Store the result
in allocation. These are optional examples for your algorithm block.

Fixed function:
"""


def _build_budget(diagnosis, parent_counts, target_sparsity, *, parent_masks=None):
    modules = {}
    recorded_counts = {}
    scores = diagnosis.get("sensitivity_scores")
    if scores is not None and not isinstance(scores, dict):
        raise ValueError("Expected D2 scores keyed by module name.")
    probes = diagnosis.get("probes", {})
    for result in diagnosis["modules"]:
        metadata = result["module"]
        name = metadata["name"]
        shape = metadata["weight_shape"]
        if len(shape) != 2 or any(type(size) is not int or size <= 0 for size in shape):
            raise ValueError(f"Expected a nonempty Linear weight shape for {name!r}.")
        if name in modules:
            raise ValueError(f"Duplicate target module {name!r}.")
        size = math.prod(shape)
        info = {
            "name": name,
            "type": metadata.get("type", "Linear"),
            "weight_count": size,
            "parameter_count": metadata.get("parameter_count", size),
            "weight_shape": shape,
        }
        if scores is None:
            info["curve"] = result["curve"]
        else:
            if name not in scores:
                raise ValueError(f"No D2 score for {name!r}.")
            info["sensitivity"] = scores[name]
            info["probes"] = probes.get(name, [])
        modules[name] = info
        if "parent_pruned" in result:
            recorded_counts[name] = result["parent_pruned"]
    if not modules:
        raise ValueError("Supply a diagnosis with at least one module.")
    if scores is not None and set(scores) != set(modules):
        raise ValueError("D2 scores must match the diagnosed modules.")
    if parent_counts is not None and (not isinstance(parent_counts, dict) or set(parent_counts) != set(modules)):
        raise ValueError("Provide parent mask counts for exactly the diagnosed modules.")
    if parent_counts is not None and any(parent_counts[name] != count for name, count in recorded_counts.items()):
        raise ValueError("The supplied parent counts differ from the D2 parent.")
    known_counts = recorded_counts if parent_counts is None else parent_counts
    parent_masks = {} if parent_masks is None else parent_masks
    if not isinstance(parent_masks, dict) or parent_masks.keys() - modules.keys():
        raise ValueError("Parent masks must be keyed by diagnosed module name.")
    for name, module in modules.items():
        count = known_counts.get(name, 0)
        if type(count) is not int or not 0 <= count <= module["weight_count"]:
            raise ValueError(f"Invalid parent removal count for {name!r}.")
        if name in parent_masks:
            mask = parent_masks[name]
            if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or list(mask.shape) != list(module["weight_shape"]):
                raise ValueError(f"{name!r} requires a boolean parent keep mask with the weight shape.")
            masked = mask.numel() - int(mask.sum())
            if name in known_counts and count != masked:
                raise ValueError(f"The parent keep mask and removal count disagree for {name!r}.")
            count = masked
        module["parent_pruned"] = count
        module["parent_sparsity"] = count / module["weight_count"]
        module["has_parent_mask"] = name in parent_masks

    try:
        rate = Decimal(str(target_sparsity))
    except InvalidOperation as error:
        raise ValueError("Provide a global sparsity in [0, 1].") from error
    if not rate.is_finite() or not 0 <= rate <= 1:
        raise ValueError("Provide a global sparsity in [0, 1].")
    total = sum(module["weight_count"] for module in modules.values())
    numerator, denominator = rate.as_integer_ratio()
    target = total * numerator // denominator
    if target < sum(info["parent_pruned"] for info in modules.values()):
        raise ValueError("The cumulative budget is below the number already pruned in the parent.")
    return modules, total, target


def _validate_counts(counts, modules, target: int) -> None:
    if set(counts) != set(modules):
        raise ValueError("Return one removal count for every input module, keyed by its full name.")
    for name, count in counts.items():
        info = modules[name]
        if type(count) is not int or not info["parent_pruned"] <= count <= info["weight_count"]:
            raise ValueError(f"{name!r} requires an integer in [{info['parent_pruned']}, {info['weight_count']}].")
    if sum(counts.values()) != target:
        raise ValueError(f"The submitted total is {sum(counts.values())}. It must equal {target} exactly.")


def _submission(reply: str) -> tuple[str, str]:
    match = re.search(r"<allocation>([\s\S]*?)(?:</allocation>|(?=<basis>)|\Z)", reply, re.I)
    basis = re.search(r"<basis>([\s\S]*?)</basis>", reply, re.I)
    if basis is None or not basis.group(1).strip():
        raise ValueError("Describe the allocation strategy in a basis block.")
    source = match.group(1) if match else reply[:basis.start()] + reply[basis.end():]
    fenced = re.fullmatch(r"\s*\x60{3}(?:python)?[ \t]*\r?\n([\s\S]*?)\x60{3}\s*", source, re.I)
    body = dedent(fenced.group(1) if fenced else source).strip()
    if not body or re.match(r"def\s+allocate(?:_sparsity)?\s*\(", body):
        raise ValueError("Fill the algorithm block and assign an integer count dict to allocation.")
    return body, basis.group(1).strip()


def _prepare_observations(modules, scores, observations) -> None:
    if set(scores) != set(modules) or any(
        not isinstance(scores[name], torch.Tensor) or list(scores[name].shape) != list(info["weight_shape"])
        for name, info in modules.items()
    ):
        raise ValueError("Supply this candidate's D1 score matrix for each target module.")
    for name, snapshot in observations.items():
        if (
            name not in modules or snapshot["module"] != name
            or list(snapshot["weight"].shape) != list(modules[name]["weight_shape"])
        ):
            raise ValueError(f"The calibration observation does not match {name!r}.")
    for name, info in modules.items():
        info["has_observation"] = name in observations


def _write_module_snapshots(work, modules, scores, observations, parent_masks):
    """Keep each module on disk so the worker can load it on demand."""
    module_paths = {}
    for index, name in enumerate(modules):
        path = work / f"module-{index}.pt"
        torch.save({
            **observations.get(name, {}), "importance": scores[name], "parent_mask": parent_masks.get(name),
        }, path)
        module_paths[name] = str(path)
    return module_paths


def run_session(
    generate, diagnosis: dict[str, Any], scores: dict[str, torch.Tensor], output: Path,
    *, target_sparsity, parent_counts: dict[str, int] | None = None,
    parent_masks: dict[str, torch.Tensor] | None = None,
    observations: dict[str, dict[str, Any]] | None = None,
    pruning_history: Any = None, d2_program: str | None = None, prior_messages=(),
    provenance: dict[str, Any] | None = None, turns: int = 3,
) -> dict[str, Any]:
    """Keep one candidate's diagnosis and validate its model-authored allocation."""
    output = Path(output).resolve()
    if output.exists() or turns < 1:
        raise ValueError("Choose a new output directory and at least one turn.")
    observations = {} if observations is None else observations
    if parent_masks is None:
        parent_masks = {
            name: values["parent_mask"]
            for name, values in observations.items()
            if values.get("parent_mask") is not None
        }
    modules, total, target = _build_budget(diagnosis, parent_counts, target_sparsity, parent_masks=parent_masks)
    _prepare_observations(modules, scores, observations)
    if pruning_history is None:
        pruning_history = diagnosis.get("pruning_history") or []
    context = {
        "candidate_id": diagnosis.get("candidate_id"),
        "target_sparsity": float(target_sparsity),
        "target_pruned": target,
        "total_weights": total,
        "d1_programs": diagnosis.get("d1_programs"),
        "d2_program": d2_program,
        "d2_mask_rule": diagnosis.get("mask_rule"),
        "d2_error_metric": diagnosis.get("metric"),
        "d2_score_kind": diagnosis.get("score_kind", "curve"),
        "d2_score_direction": diagnosis.get("score_direction", "higher_is_more_sensitive"),
        "d2_analysis": diagnosis.get("sensitivity_analysis", diagnosis.get("basis")),
        "pruning_history": pruning_history,
        "modules": modules,
    }
    messages = [
        {"role": "system", "content": _TASK + _ALLOCATION_TEMPLATE},
        *[message for message in prior_messages if message["role"] in {"assistant", "user"}],
        {"role": "user", "content": (
            "Continue this same candidate. Fill the allocation algorithm block and describe its basis.\n"
            + json.dumps(context, ensure_ascii=False, allow_nan=False)
        )},
    ]
    attempts = []
    with tempfile.TemporaryDirectory(prefix="rsi-allocation-session-") as temporary:
        work = Path(temporary)
        snapshot = work / "allocation.pt"
        module_paths = _write_module_snapshots(work, modules, scores, observations, parent_masks)
        torch.save({
            "module_data": modules, "module_paths": module_paths,
            "allocation_context": context, "target_pruned": target,
        }, snapshot)
        for turn in range(1, turns + 1):
            print(f"Allocation model turn {turn}", flush=True)
            reply = generate(messages)
            record = {"turn": turn}
            try:
                body, basis = _submission(reply)
                code = _ALLOCATION_TEMPLATE.replace("<ALGORITHM>", indent(body, "    "))
                counts = run_program(code, "allocate_sparsity", snapshot, work / f"turn-{turn}")["counts"]
                _validate_counts(counts, modules, target)
            except (ValueError, SyntaxError) as error:
                record["error"] = str(error)[:1000]
                attempts.append(record)
                messages.extend([
                    {"role": "assistant", "content": reply[:2000]},
                    {"role": "user", "content": "Revise the algorithm block. Validation reported: " + record["error"]},
                ])
                print(f"Allocation rejected: {record['error']}; reply: {reply[:700]!r}", flush=True)
            else:
                attempts.append({**record, "accepted": True})
                break
        else:
            raise RuntimeError(f"No feasible allocation program was submitted in {turns} turns.")

    report = {
        "candidate_id": diagnosis.get("candidate_id"),
        "requested_global_sparsity": str(target_sparsity),
        "global_sparsity": target / total,
        "total_weights": total,
        "target_pruned": target,
        "allocation_analysis": basis,
        "pruning_history": pruning_history,
        "d2_mask_rule": diagnosis.get("mask_rule"),
        "modules": {
            name: {
                "weight_count": info["weight_count"],
                "parent_pruned": info["parent_pruned"],
                "target_pruned": counts[name],
                "newly_pruned": counts[name] - info["parent_pruned"],
                "target_sparsity": counts[name] / info["weight_count"],
            }
            for name, info in modules.items()
        },
        "provenance": provenance or {},
        "turns": attempts,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".allocation-", dir=output.parent) as temporary:
        bundle = Path(temporary) / "result"
        bundle.mkdir()
        (bundle / "allocate_sparsity.py").write_text(code, encoding="utf-8")
        (bundle / "allocation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        bundle.rename(output)
    return report


@dataclass
class _CandidateInputs:
    model: torch.nn.Module
    tokenizer: Any
    diagnosis: dict[str, Any]
    scores: dict[str, torch.Tensor]
    observations: dict[str, dict[str, Any]]
    parent_masks: dict[str, torch.Tensor]
    checkpoint: Path


def _load_parent_masks(diagnosis, parent_mask_path=None):
    mask_record = diagnosis["provenance"].get("parent_masks")
    mask_path = parent_mask_path or (Path(mask_record["path"]) if mask_record else None)
    parent_masks = {}
    if mask_path is not None:
        mask_path = mask_path.resolve(strict=True)
        if mask_record and _file_sha256(mask_path) != mask_record["sha256"]:
            raise ValueError("The parent mask file used for D2 has changed.")
        masks = torch.load(mask_path, map_location="cpu", weights_only=True)
        if not isinstance(masks, dict):
            raise ValueError("Provide a mapping from module names to parent keep masks.")
        diagnosed = {result["module"]["name"] for result in diagnosis["modules"]}
        parent_masks = {name: mask for name, mask in masks.items() if name in diagnosed}
    return parent_masks


def _load_d1_score(module: str, record: dict[str, str]) -> torch.Tensor:
    path = Path(record["path"])
    if _file_sha256(path) != record["sha256"]:
        raise ValueError(f"The saved D1 scores used for {module!r} have changed.")
    return torch.load(path, map_location="cpu", weights_only=True)


def _load_candidate_inputs(
    directory: Path, target_sparsity, *, device: str,
    parent_counts: dict[str, int] | None = None, parent_mask_path: Path | None = None,
) -> _CandidateInputs:
    """Reopen the D2 parent's model, observations, and D1 scores for pruning and mask construction."""
    directory = Path(directory).resolve(strict=True)
    diagnosis = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    diagnosis.setdefault("candidate_id", directory.name)
    origin = diagnosis["provenance"]
    parent_masks = _load_parent_masks(diagnosis, parent_mask_path)
    modules, _, _ = _build_budget(diagnosis, parent_counts, target_sparsity, parent_masks=parent_masks)
    checkpoint = Path(origin["checkpoint"]).resolve(strict=True)
    raw = Path(origin["calibration_file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != origin["calibration_sha256"]:
        raise ValueError("The D2 calibration text has changed.")
    programs = {}
    scores = {}
    bundled_sources = diagnosis.get("d1_programs", {})
    score_files = origin.get("d1_scores", {})
    for name in modules:
        d1 = origin["d1_programs"][name]
        source = bundled_sources[name].encode("utf-8") if name in bundled_sources else Path(d1["path"]).read_bytes()
        if hashlib.sha256(source).hexdigest() != d1["sha256"]:
            raise ValueError(f"The D1 program used for {name!r} has changed.")
        programs[name] = source.decode("utf-8")
        if name in score_files:
            scores[name] = _load_d1_score(name, score_files[name])


    from transformers import AutoModelForImageTextToText, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    tokenizer.padding_side = "left"
    texts = [line for line in raw.decode("utf-8").splitlines() if line.strip()]
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=origin["max_length"], return_tensors="pt")
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16, device_map={"": device},
    )
    model.eval()
    snapshots = capture_modules(model, {
        "input_ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"], "use_cache": False,
    }, list(modules))
    with tempfile.TemporaryDirectory(prefix="rsi-candidate-d1-") as temporary:
        work = Path(temporary)
        for index, snapshot in enumerate(snapshots):
            name = snapshot["module"]
            if name in scores:
                continue
            state = work / f"observation-{index}.pt"
            job = work / f"scores-{index}"
            torch.save(snapshot, state)
            run_program(programs[name], "importance", state, job)
            scores[name] = torch.load(job / "scores.pt", weights_only=True, map_location="cpu")

    diagnosis["d1_programs"] = programs
    return _CandidateInputs(
        model=model, tokenizer=tokenizer, diagnosis=diagnosis, scores=scores,
        observations={snapshot["module"]: snapshot for snapshot in snapshots},
        parent_masks=parent_masks, checkpoint=checkpoint,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnosis-result", type=Path, required=True, help="One candidate's D2 result directory")
    parser.add_argument("--target-sparsity", required=True, help="Cumulative fraction of the diagnosed weights, in [0, 1]")
    parser.add_argument("--parent-counts", type=Path, help="JSON parent counts, with D2 counts used by default")
    parser.add_argument("--parent-masks", type=Path, help="Torch file of parent keep masks, with the D2 file used by default")
    parser.add_argument("--pruning-history", type=Path, help="JSON pruning feedback, with D2 history used by default")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--turns", type=int, default=3)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory.")
    directory = args.diagnosis_result.resolve(strict=True)
    parent_counts = json.loads(args.parent_counts.read_text(encoding="utf-8")) if args.parent_counts else None
    pruning_history = json.loads(args.pruning_history.read_text(encoding="utf-8")) if args.pruning_history else None
    inputs = _load_candidate_inputs(
        directory, args.target_sparsity, device=args.device,
        parent_counts=parent_counts, parent_mask_path=args.parent_masks,
    )
    provenance = {"diagnosis_result": str(directory), "checkpoint": str(inputs.checkpoint)}
    if args.parent_masks is not None:
        mask_path = args.parent_masks.resolve(strict=True)
        provenance["parent_masks"] = {"path": str(mask_path), "sha256": _file_sha256(mask_path)}
    report = run_session(
        lambda messages: _generate(
            inputs.model, inputs.tokenizer, messages, max_new_tokens=1100, assistant_prefix="<allocation>\n",
        ),
        inputs.diagnosis, inputs.scores, args.output_dir,
        target_sparsity=args.target_sparsity, parent_counts=parent_counts, parent_masks=inputs.parent_masks,
        observations=inputs.observations, pruning_history=pruning_history,
        d2_program=(directory / "sensitivity.py").read_text(encoding="utf-8"),
        turns=args.turns, provenance=provenance,
    )
    print(json.dumps({"output": str(args.output_dir.resolve()), "target_pruned": report["target_pruned"]}), flush=True)


if __name__ == "__main__":
    main()
