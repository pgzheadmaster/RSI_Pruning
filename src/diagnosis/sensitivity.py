"""Discover module sensitivity for one existing D1 candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from .examples import SENSITIVITY_REFERENCES
from .importance import _generate, _score_expression, _unfence
from .information import capture_modules
from .probe import MASK_RULE, LinearProbe
from .validator import run_program


_SENSITIVITY_TEMPLATE = """def sensitivity(api, module, rates):
    valid = api.token_mask()
    W = api.weight(module).float()
    X = api.input(module)[valid].float()
    Y = api.output(module)[valid].float()
    S = api.importance(module)
    input_l2 = X.norm(dim=0, keepdim=True)
    output_l2 = Y.norm(dim=0).unsqueeze(1)
    module_info = api.structure(module)
    context = api.context(module)
    parent_mask = api.parent_mask(module)
    parent_sparsity = context["current_module"]["parent_sparsity"]
    target_sparsity = context["target_sparsity"]
    probe_points = api.probe_points(module)
    scores = {expression}
    return scores
"""


_TASK = """Continue this D1 candidate. Fill the score expression in the fixed
sensitivity function below. The framework supplies the rest of the function.
Submit one Python assignment in the form scores = <your expression>, optionally
inside <sensitivity>...</sensitivity>. Choose the information and formula yourself.
Return a real scalar or one real score per rate as a list or 1-D tensor.
Rates are cumulative sparsities. Use the same output kind and meaning across
modules. Higher scores mean the module is more sensitive to further pruning.
In <basis>...</basis> explain the score and why it can be compared across modules.

W and S have shape [out, in]. X and Y share the same valid calibration tokens,
with input and output channels respectively. input_l2 and output_l2 are aligned
to the corresponding weight axes. context includes D1 source, parent sparsity,
pruning feedback, and inspection outputs. probe_points maps requested rates to
local reconstruction errors. Torch is preloaded.

Optional actions before submission, one per reply:
- <example>owl</example>, <example>dlp</example>, or <example>probe</example>.
- <inspect module="0">def inspect(api, module): ...</inspect> to compute a
  small summary for the listed module index using the same tensor readers.
- <probe>0 0.4</probe> for a local measurement on a probeable module index at
  cumulative sparsity 0.4. It places a temporary row-wise mask using D1
  scores, preserving the existing sparse state.
You can submit without using any tool.

Fixed function:
"""


def _submission(reply: str) -> tuple[str, str] | None:
    block = re.search(r"<sensitivity>([\s\S]*?)(?:</sensitivity>|(?=<basis>)|\Z)", reply, re.I)
    rationale = re.search(r"<basis>([\s\S]*?)</basis>", reply, re.I)
    if block is None and rationale is None:
        return None
    if rationale is None or not rationale.group(1).strip():
        raise ValueError("Give the score interpretation in a basis block.")
    source = block.group(1) if block else reply[:rationale.start()] + reply[rationale.end():]
    return _score_expression(source), rationale.group(1).strip()


def _module_context(snapshot: dict[str, Any], index: int) -> dict[str, Any]:
    name = snapshot["module"]
    weight, scores = snapshot["weight"], snapshot.get("importance")
    if (
        weight.ndim != 2 or not weight.numel()
        or not isinstance(scores, torch.Tensor) or scores.shape != weight.shape
        or scores.is_complex() or not torch.isfinite(scores).all().item()
    ):
        raise ValueError(f"{name}: provide the candidate's finite D1 scores with the weight shape.")
    capture = snapshot["captures"][0]
    valid = snapshot["token_mask"]
    valid_tokens = int(valid.sum())
    if (
        valid.dtype != torch.bool or not valid_tokens
        or capture["input"].shape != (*valid.shape, weight.shape[1])
        or capture["output"].shape != (*valid.shape, weight.shape[0])
    ):
        raise ValueError(f"{name}: provide aligned Linear observations with valid tokens.")
    parent_mask = snapshot.get("parent_mask")
    parent_pruned = snapshot.get("parent_pruned", 0)
    if parent_mask is not None:
        if (
            not isinstance(parent_mask, torch.Tensor) or parent_mask.dtype != torch.bool
            or parent_mask.shape != weight.shape
        ):
            raise ValueError(f"{name}: the parent keep mask must match the weight in shape and have boolean values.")
        masked = weight.numel() - int(parent_mask.sum())
        if "parent_pruned" in snapshot and masked != parent_pruned:
            raise ValueError(f"{name}: the parent count and keep mask disagree.")
        if masked and torch.count_nonzero(weight[~parent_mask]).item():
            raise ValueError(f"{name}: pruned positions in the keep mask must already be zero in the capture.")
        parent_pruned = masked
    if type(parent_pruned) is not int or not 0 <= parent_pruned <= weight.numel():
        raise ValueError(f"{name}: invalid number of parent-pruned weights.")
    return {
        "index": index,
        "module": {**snapshot["metadata"], "name": name, "weight_shape": list(weight.shape)},
        "valid_tokens": valid_tokens,
        "parent_pruned": parent_pruned,
        "parent_sparsity": parent_pruned / weight.numel(),
        "probeable": parent_mask is not None or parent_pruned == 0,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_session(
    generate: Callable[[list[dict[str, str]]], str],
    snapshots: Sequence[dict[str, Any]],
    output: Path,
    *,
    candidate_id: str,
    d1_programs: Mapping[str, str],
    target_sparsity: float,
    rates: Sequence[float] | None = None,
    pruning_history: Any = None,
    max_probes: int = 2,
    reference_example: bool = False,
    turns: int = 4,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one candidate's D2 program on its calibration observations."""
    started = perf_counter()
    output = Path(output).resolve()
    if output.exists() or not candidate_id.strip() or turns < 1 or max_probes < 0:
        raise ValueError("Provide an existing candidate ID, a new output path, and valid tool limits.")
    target_sparsity = float(target_sparsity)
    rates = (target_sparsity,) if rates is None else tuple(float(rate) for rate in rates)
    if (
        not 0 <= target_sparsity <= 1 or not rates or len(set(rates)) != len(rates)
        or any(not 0 <= rate <= 1 for rate in rates)
    ):
        raise ValueError("Provide a target and distinct cumulative sparsity rates in [0, 1].")
    modules = [snapshot["module"] for snapshot in snapshots]
    if not modules or len(set(modules)) != len(modules) or set(d1_programs) != set(modules):
        raise ValueError("Supply distinct modules and matching D1 programs for this candidate.")
    if any(not isinstance(source, str) or not source.strip() for source in d1_programs.values()):
        raise ValueError("Each module needs the source of its inherited D1 program.")

    module_data = [_module_context(snapshot, index) for index, snapshot in enumerate(snapshots)]
    inspections: dict[str, list[Any]] = {}
    context = {
        "candidate_id": candidate_id,
        "target_sparsity": target_sparsity,
        "rates": rates,
        "pruning_history": [] if pruning_history is None else pruning_history,
        "modules": module_data,
        "d1_programs": [
            {"modules": [name for name in modules if d1_programs[name] == source], "source": source}
            for source in dict.fromkeys(d1_programs.values())
        ],
        "inspection_results": inspections,
        "probe_budget": max_probes,
    }
    task = _TASK + _SENSITIVITY_TEMPLATE.format(expression="<EXPRESSION>")
    if reference_example:
        task += "\nOptional references:\n" + "\n".join(SENSITIVITY_REFERENCES.values())
    messages = [
        {"role": "system", "content": task},
        {"role": "user", "content": json.dumps(context, ensure_ascii=False, allow_nan=False)},
    ]
    probes: dict[int, LinearProbe] = {}
    measurements: dict[str, dict[float, dict[str, Any]]] = {}
    with tempfile.TemporaryDirectory(prefix="rsi-sensitivity-") as temporary:
        work = Path(temporary)

        def execute(code: str, entry: str, index: int, turn: int) -> dict[str, Any]:
            name = modules[index]
            snapshot_path = work / f"observation-{index}.pt"
            torch.save({
                **snapshots[index], "rates": rates,
                "sensitivity_context": {**context, "current_module": module_data[index]},
                "probe_points": {
                    rate: point["relative_reconstruction_error"]
                    for rate, point in measurements.get(name, {}).items()
                },
            }, snapshot_path)
            try:
                return run_program(code, entry, snapshot_path, work / f"{turn}-{entry}-{index}")
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error

        for turn in range(1, turns + 1):
            reply = generate(messages)
            try:
                submission = _submission(reply)
                if submission:
                    expression, basis = submission
                    code = _SENSITIVITY_TEMPLATE.format(expression=expression)
                    results = [execute(code, "sensitivity", index, turn) for index in range(len(modules))]
                    kind = results[0]["score_kind"]
                    if any(result["score_kind"] != kind for result in results):
                        raise ValueError("Use the same scalar or curve output kind for all modules.")
                    break

                probe = re.fullmatch(r"<probe>\s*(\d+)\s+([^\s<>]+)\s*</probe>", reply.strip(), re.I)
                inspect = re.fullmatch(r'<inspect\s+module="(\d+)">([\s\S]*?)</inspect>', reply.strip(), re.I)
                example = re.fullmatch(r"<example>\s*(owl|dlp|probe)\s*</example>", reply.strip(), re.I)
                if probe or inspect:
                    index = int((probe or inspect).group(1))
                    if index >= len(modules):
                        raise ValueError("Choose a module index from this candidate.")
                    name = modules[index]
                    if inspect:
                        result = execute(_unfence(inspect.group(2)), "inspect", index, turn)
                        observation = result["observation"]
                        inspections.setdefault(name, []).append(observation)
                        feedback = {"module": name, "observation": observation}
                    else:
                        rate = float(probe.group(2))
                        if not 0 <= rate <= 1 or not module_data[index]["probeable"]:
                            raise ValueError("Choose a probeable module and cumulative sparsity in [0, 1].")
                        points = measurements.setdefault(name, {})
                        if rate not in points:
                            if sum(map(len, measurements.values())) >= max_probes:
                                raise ValueError("The probe budget has been used.")
                            if index not in probes:
                                probes[index] = LinearProbe(snapshots[index])
                            tool = probes[index]
                            points[rate] = {
                                "sparsity": rate,
                                "realized_sparsity": tool.realized_sparsity(rate),
                                "relative_reconstruction_error": tool.measure(rate),
                                "mask_rule": MASK_RULE,
                            }
                        feedback = {"module": name, "probe": points[rate]}
                elif example:
                    feedback = {"reference": SENSITIVITY_REFERENCES[example.group(1).lower()]}
                elif re.fullmatch(r"<example\s*/>", reply.strip(), re.I):
                    feedback = {"references": SENSITIVITY_REFERENCES}
                else:
                    raise ValueError("Submit a scores expression and basis, or request one optional tool.")
            except (ValueError, SyntaxError) as error:
                feedback = {"error": str(error)[:1000]}
            messages.extend([
                {"role": "assistant", "content": reply},
                {"role": "user", "content": json.dumps(feedback, ensure_ascii=False, allow_nan=False)},
            ])
        else:
            raise RuntimeError(f"No valid D2 expression submitted for {candidate_id!r}. Last response: {feedback}")

    scores = {}
    for name, result in zip(modules, results):
        values = result["scores"]
        scores[name] = values if kind == "scalar" else [
            {"sparsity": rate, "score": value} for rate, value in zip(rates, values)
        ]
    report = {
        "candidate_id": candidate_id,
        "target_sparsity": target_sparsity,
        "rates": rates,
        "score_kind": kind,
        "score_direction": "higher_is_more_sensitive",
        "expression": expression,
        "sensitivity_analysis": basis,
        "sensitivity_scores": scores,
        "modules": module_data,
        "d1_programs": dict(d1_programs),
        "pruning_history": context["pruning_history"],
        "inspection_results": inspections,
        "probes": {name: list(points.values()) for name, points in measurements.items() if points},
        "provenance": provenance or {},
        "timing_seconds": {"total": perf_counter() - started},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sensitivity-", dir=output.parent) as temporary:
        bundle = Path(temporary) / "result"
        bundle.mkdir()
        (bundle / "sensitivity.py").write_text(code, encoding="utf-8")
        (bundle / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        bundle.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--target", nargs=2, action="append", required=True, metavar=("MODULE", "D1_PROGRAM"))
    parser.add_argument("--d1-scores", nargs=2, action="append", default=[], metavar=("MODULE", "SCORES_PT"))
    parser.add_argument("--target-sparsity", type=float, required=True)
    parser.add_argument("--rates", nargs="+", type=float)
    parser.add_argument("--parent-counts", type=Path, help="JSON mapping of modules to parent-pruned counts")
    parser.add_argument("--parent-masks", type=Path, help="Torch file mapping modules to boolean parent keep masks")
    parser.add_argument("--pruning-history", type=Path, help="JSON with previous pruning strategies and feedback")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--max-probes", type=int, default=2)
    parser.add_argument("--reference-example", action="store_true")
    parser.add_argument("--turns", type=int, default=4)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory.")
    programs = {name: Path(path).resolve(strict=True) for name, path in args.target}
    score_files = {name: Path(path).resolve(strict=True) for name, path in args.d1_scores}
    if len(programs) != len(args.target) or len(score_files) != len(args.d1_scores) or score_files.keys() - programs.keys():
        parser.error("Provide distinct target modules and match any saved scores to those targets.")

    from transformers import AutoModelForImageTextToText, AutoTokenizer

    torch.set_num_threads(args.cpu_threads)
    checkpoint = args.checkpoint.resolve(strict=True)
    raw = args.calibration.read_bytes()
    texts = [line for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not texts:
        parser.error("Provide nonempty calibration text.")
    parent_counts = json.loads(args.parent_counts.read_text(encoding="utf-8")) if args.parent_counts else {}
    parent_mask_path = args.parent_masks.resolve(strict=True) if args.parent_masks else None
    parent_masks = torch.load(parent_mask_path, weights_only=True, map_location="cpu") if parent_mask_path else {}
    history = json.loads(args.pruning_history.read_text(encoding="utf-8")) if args.pruning_history else []
    if not isinstance(parent_counts, dict) or not isinstance(parent_masks, dict):
        parser.error("Provide a module mapping for parent counts and masks.")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    tokenizer.padding_side = "left"
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16, device_map={"": args.device},
    )
    model.eval()
    snapshots = capture_modules(model, {
        "input_ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"], "use_cache": False,
    }, list(programs))

    d1_programs = {}
    program_records = {}
    score_records = {}
    with tempfile.TemporaryDirectory(prefix="rsi-sensitivity-d1-") as temporary:
        directory = Path(temporary)
        for index, snapshot in enumerate(snapshots):
            name = snapshot["module"]
            source = programs[name].read_bytes()
            d1_programs[name] = source.decode("utf-8")
            program_records[name] = {"path": str(programs[name]), "sha256": hashlib.sha256(source).hexdigest()}
            if name in score_files:
                scores_path = score_files[name]
                score_records[name] = {"path": str(scores_path), "sha256": _file_sha256(scores_path)}
            else:
                snapshot_path = directory / f"observation-{index}.pt"
                worker = directory / f"worker-{index}"
                torch.save(snapshot, snapshot_path)
                run_program(d1_programs[name], "importance", snapshot_path, worker)
                scores_path = worker / "scores.pt"
            snapshot["importance"] = torch.load(scores_path, map_location="cpu", weights_only=True)
            if name in parent_counts:
                snapshot["parent_pruned"] = parent_counts[name]
            if name in parent_masks:
                snapshot["parent_mask"] = parent_masks[name]

    report = run_session(
        lambda messages: _generate(model, tokenizer, messages, max_new_tokens=900),
        snapshots, args.output_dir, candidate_id=args.candidate_id, d1_programs=d1_programs,
        target_sparsity=args.target_sparsity, rates=args.rates, pruning_history=history,
        max_probes=args.max_probes, reference_example=args.reference_example, turns=args.turns,
        provenance={
            "checkpoint": str(checkpoint),
            "calibration_file": str(args.calibration.resolve()),
            "calibration_sha256": hashlib.sha256(raw).hexdigest(),
            "calibration_samples": len(texts),
            "max_length": 128,
            "d1_programs": program_records,
            "d1_scores": score_records,
            "parent_masks": (
                {"path": str(parent_mask_path), "sha256": _file_sha256(parent_mask_path)}
                if parent_mask_path else None
            ),
        },
    )
    print(json.dumps({"output": str(args.output_dir.resolve()), "score_kind": report["score_kind"]}))


if __name__ == "__main__":
    main()
