"""Evaluate P3 masks on a shared Gate, select a candidate, and record feedback."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

from .benchmark_data import DEFAULT_DATA_DIR, sha256, verify_gate
from .gate_metrics import GateMetrics
from .packed import PackedParent


@dataclass
class Candidate:
    candidate_id: str
    report_path: Path
    mask_path: Path
    modules: dict
    target_pruned: int
    checkpoint: Path | None
    parent_mask: dict | None
    calibration: dict
    artifacts: dict


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_candidate(path: Path) -> Candidate:
    path = path.resolve(strict=True)
    report_path = path / "mask_report.json" if path.is_dir() else path
    report = _read_json(report_path)
    candidate_id = report.get("candidate_id") or report_path.parent.name
    modules = report["modules"]
    for name, info in modules.items():
        shape = info["weight_shape"]
        if len(shape) != 2 or any(type(dim) is not int or dim <= 0 for dim in shape):
            raise ValueError(f"{candidate_id} {name}: expected a two-dimensional Linear weight.")
        parent = info["parent_pruned"]
        pruned = info["pruned"]
        if (
            math.prod(shape) != info["weight_count"] or type(parent) is not int or type(pruned) is not int
            or not 0 <= parent <= pruned <= info["weight_count"]
            or pruned - parent != info["newly_pruned"]
        ):
            raise ValueError(f"{candidate_id} {name}: inconsistent P3 removal counts.")
    target = report["target_pruned"]
    if (
        not modules or type(target) is not int
        or sum(info["weight_count"] for info in modules.values()) != report["total_weights"]
        or sum(info["pruned"] for info in modules.values()) != target
        or report["pruned"] != target
    ):
        raise ValueError(f"{candidate_id}: inconsistent total P3 mask budget.")
    mask_path = (report_path.parent / report["mask_file"]).resolve(strict=True)
    mask_path.relative_to(report_path.parent)

    origin = report.get("provenance") or {}
    artifacts = {"mask_report": str(report_path), "mask_report_sha256": sha256(report_path), "masks": str(mask_path)}
    checkpoint = None
    if origin.get("allocation_result"):
        p1_path = Path(origin["allocation_result"]).resolve(strict=True)
        if "allocation_sha256" in origin and sha256(p1_path) != origin["allocation_sha256"]:
            raise ValueError(f"{candidate_id}: the P1 report has changed since P3.")
        allocation = _read_json(p1_path)
        if (
            allocation.get("candidate_id") not in (None, candidate_id) or allocation["target_pruned"] != target
            or set(allocation["modules"]) != set(modules)
            or any(
                info["target_pruned"] != modules[name]["pruned"] or info["parent_pruned"] != modules[name]["parent_pruned"]
                or info["weight_count"] != modules[name]["weight_count"]
                for name, info in allocation["modules"].items()
            )
        ):
            raise ValueError(f"{candidate_id}: the P3 mask budget differs from P1.")
        artifacts["allocation_report"] = str(p1_path)
        allocation_program = p1_path.with_name("allocate_sparsity.py")
        if allocation_program.is_file():
            artifacts["allocation_program"] = str(allocation_program)
        checkpoint = (allocation.get("provenance") or {}).get("checkpoint")

    if origin.get("grouping_result"):
        p2_path = Path(origin["grouping_result"]).resolve(strict=True)
        if "grouping_sha256" in origin and sha256(p2_path) != origin["grouping_sha256"]:
            raise ValueError(f"{candidate_id}: the P2 report has changed since P3.")
        artifacts["grouping_report"] = str(p2_path)
        grouping_program = p2_path.with_name("construct_groups.py")
        if grouping_program.is_file():
            artifacts["grouping_program"] = str(grouping_program)

    calibration = {}
    if origin.get("diagnosis_result"):
        d2_path = Path(origin["diagnosis_result"]).resolve(strict=True) / "report.json"
        diagnosis = _read_json(d2_path)
        if diagnosis.get("candidate_id") not in (None, candidate_id):
            raise ValueError(f"{candidate_id}: the recorded D2 result belongs to another candidate.")
        diagnosis_origin = diagnosis.get("provenance") or {}
        diagnosis_checkpoint = diagnosis_origin.get("checkpoint")
        if checkpoint and diagnosis_checkpoint and Path(checkpoint).resolve() != Path(diagnosis_checkpoint).resolve():
            raise ValueError(f"{candidate_id}: P1 and D2 identify different parent checkpoints.")
        checkpoint = checkpoint or diagnosis_checkpoint
        calibration = {"path": diagnosis_origin.get("calibration_file"), "sha256": diagnosis_origin.get("calibration_sha256")}
        artifacts["diagnosis_report"] = str(d2_path)
        sensitivity_program = d2_path.with_name("sensitivity.py")
        if sensitivity_program.is_file():
            artifacts["sensitivity_program"] = str(sensitivity_program)
    return Candidate(
        candidate_id, report_path, mask_path, modules, target, Path(checkpoint).resolve() if checkpoint else None,
        origin.get("parent_masks"), calibration, artifacts,
    )


def _family(candidates: list[Candidate], override: Path | None) -> Path:
    identities = {row.candidate_id for row in candidates}
    if len(identities) != len(candidates):
        raise ValueError("Provide distinct candidate IDs.")
    first = candidates[0]
    contract = {name: (info["weight_shape"], info["parent_pruned"]) for name, info in first.modules.items()}
    for row in candidates[1:]:
        if row.target_pruned != first.target_pruned or contract != {
            name: (info["weight_shape"], info["parent_pruned"]) for name, info in row.modules.items()
        }:
            raise ValueError("Gate candidates must start with the same parent and target the same cumulative sparsity.")
    recorded = {row.checkpoint for row in candidates if row.checkpoint is not None}
    if override is not None:
        checkpoint = override.resolve(strict=True)
    elif len(recorded) == 1:
        checkpoint = recorded.pop().resolve(strict=True)
    else:
        raise ValueError("Supply --checkpoint if the candidates lack a shared parent checkpoint path.")
    if recorded - {checkpoint}:
        raise ValueError("The candidates identify different parent checkpoints.")
    return checkpoint


def _parents(candidates: list[Candidate], override: Path | None) -> dict[str, torch.Tensor]:
    records = [row.parent_mask for row in candidates if row.parent_mask]
    info = candidates[0].modules
    if override is None and not records:
        if any(module["parent_pruned"] for module in info.values()):
            raise ValueError("Supply the parent keep masks for this previously pruned generation.")
        return {}
    path = override or Path(records[0]["path"])
    if records:
        checksum = sha256(path)
        if any(record["sha256"] != checksum for record in records):
            raise ValueError("The candidates identify different parent masks.")
    masks = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(masks, dict):
        raise ValueError("Expected a mapping of parent Linear names to boolean masks.")
    for name, module in info.items():
        mask = masks.get(name)
        if (mask is not None or module["parent_pruned"]) and not _valid_mask(
            mask, module["weight_shape"], module["parent_pruned"],
        ):
            raise ValueError(f"{name}: invalid parent mask shape or removal count.")
    return {name: tensor for name, tensor in masks.items() if name in info}


def _valid_mask(mask, shape, pruned) -> bool:
    return (
        isinstance(mask, torch.Tensor) and mask.dtype == torch.bool and mask.layout == torch.strided
        and list(mask.shape) == list(shape) and mask.numel() - int(mask.sum().item()) == pruned
    )


def _read_masks(candidate: Candidate, parents: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    masks = torch.load(candidate.mask_path, map_location="cpu", weights_only=True)
    if not isinstance(masks, dict) or set(masks) != set(candidate.modules):
        raise ValueError(f"{candidate.candidate_id}: mask names differ from the P3 report.")
    for name, mask in masks.items():
        info = candidate.modules[name]
        if not _valid_mask(mask, info["weight_shape"], info["pruned"]):
            raise ValueError(f"{candidate.candidate_id} {name}: mask shape or removal count differs from the P3 report.")
        if name in parents and (mask & ~parents[name]).any().item():
            raise ValueError(f"{candidate.candidate_id} {name}: mask would restore a parent removal.")
    return masks


def _weights(model, modules: dict) -> dict[str, torch.Tensor]:
    weights = {}
    for name, info in modules.items():
        module = model.get_submodule(name)
        if not isinstance(module, torch.nn.Linear) or list(module.weight.shape) != info["weight_shape"]:
            raise ValueError(f"{name}: the parent's Linear differs from the P3 mask shape.")
        weights[name] = module.weight
    if len({id(weight) for weight in weights.values()}) != len(weights):
        raise ValueError("The candidate scope contains a shared Linear parameter more than once.")
    return weights


@contextmanager
def temporary_masks(weights: dict[str, torch.Tensor], masks: dict[str, torch.Tensor] | PackedParent,
                    *, parent: PackedParent | None = None):
    """Zero masked weights in memory and restore the parent even on failure."""
    packed = isinstance(masks, PackedParent)
    names = masks.modules if packed else masks
    if parent is not None and parent.modules.keys() != names.keys():
        raise ValueError("Temporary packed mask scope differs from the parent.")

    def removed(name, weight):
        keep = masks.keep(name) if packed else masks[name]
        removal = ~keep.to(device=weight.device)
        if parent is not None:
            removal &= parent.keep(name).to(device=weight.device)
        return removal

    saved = []
    with torch.no_grad():
        try:
            for name in names:
                weight = weights[name]
                removal = removed(name, weight)
                values = weight.masked_select(removal).cpu()
                saved.append((name, weight, values))
                weight.masked_fill_(removal, 0)
            yield
        finally:
            for name, weight, values in reversed(saved):
                weight.masked_scatter_(removed(name, weight), values.to(device=weight.device))


def select(rows: list[dict]) -> dict:
    """Prefer lower PPL, then higher mean accuracy, then the candidate ID."""
    by_ppl = sorted(rows, key=lambda row: (row["wikitext2"]["ppl"], -row["mean_accuracy"], row["candidate_id"]))
    by_accuracy = sorted(rows, key=lambda row: (-row["mean_accuracy"], row["wikitext2"]["ppl"], row["candidate_id"]))
    conflicts = [
        {"ppl_prefers": a["candidate_id"], "accuracy_prefers": b["candidate_id"]}
        for index, a in enumerate(by_ppl) for b in by_ppl[index + 1:]
        if a["wikitext2"]["ppl"] < b["wikitext2"]["ppl"] and a["mean_accuracy"] < b["mean_accuracy"]
    ]
    return {
        "selected_candidate": by_ppl[0]["candidate_id"],
        "ppl_order": [row["candidate_id"] for row in by_ppl],
        "mean_accuracy_order": [row["candidate_id"] for row in by_accuracy],
        "ranking_conflicts": conflicts,
    }


def _load_model(path: Path, device: str):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(path, local_files_only=True)
    architectures = config.architectures or []
    auto_model = AutoModelForCausalLM
    if any(name.endswith(("ForConditionalGeneration", "ForImageTextToText")) for name in architectures):
        from transformers import AutoModelForImageTextToText

        auto_model = AutoModelForImageTextToText
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
    model = auto_model.from_pretrained(path, config=config, local_files_only=True, dtype=dtype, device_map={"": device})
    return model.eval(), AutoTokenizer.from_pretrained(path, local_files_only=True)


def run(
    candidates: list[Candidate], gate: Path, output: Path, *,
    checkpoint_override: Path | None = None, parent_masks: Path | None = None,
    device: str = "cuda:0", ppl_tokens: int = 32768, questions_per_task: int = 256,
    context_length: int = 1024, batch_size: int = 4,
) -> dict:
    output = output.resolve()
    if output.exists():
        raise ValueError("Choose a new evaluation output directory.")
    if not candidates:
        raise ValueError("Supply at least one candidate mask.")
    gate = gate.resolve(strict=True)
    manifest = verify_gate(gate)
    gate_digests = {item["sha256"] for item in manifest["tasks"].values()}
    for row in candidates:
        calibration = row.calibration
        if (
            calibration.get("sha256") in gate_digests
            or (calibration.get("path") and Path(calibration["path"]).resolve().is_relative_to(gate))
        ):
            raise ValueError(f"{row.candidate_id}: calibration and Gate must use separate data.")
    checkpoint = _family(candidates, checkpoint_override)
    parents = _parents(candidates, parent_masks)

    model, tokenizer = _load_model(checkpoint, device)
    weights = _weights(model, candidates[0].modules)
    scorer = GateMetrics(
        model, tokenizer, gate, ppl_tokens=ppl_tokens, questions_per_task=questions_per_task,
        context_length=context_length, batch_size=batch_size,
    )
    evaluations = []
    for candidate in candidates:
        print(f"Evaluating candidate {candidate.candidate_id}", flush=True)
        masks = _read_masks(candidate, parents)
        with temporary_masks(weights, masks):
            metrics = scorer.score()
        del masks
        evaluations.append({"candidate_id": candidate.candidate_id, **metrics})
        print(json.dumps({
            "candidate_id": candidate.candidate_id, "ppl": metrics["wikitext2"]["ppl"],
            "mean_accuracy": metrics["mean_accuracy"],
        }), flush=True)
    selection = select(evaluations)
    feedback = {**selection, "candidates": evaluations}
    report = {
        "parent_checkpoint": str(checkpoint), "target_pruned": candidates[0].target_pruned,
        "gate_manifest_sha256": sha256(gate / "manifest.json"),
        "settings": {
            "split": manifest["split"], "seed": manifest["seed"], "ppl_tokens": ppl_tokens,
            "questions_per_task": questions_per_task, "context_length": context_length, "batch_size": batch_size,
            "choice_scoring": "zero-shot answer-letter log-likelihood", "truncated_questions": scorer.truncated,
        },
        **selection,
        "candidates": [
            {**metrics, "artifacts": candidate.artifacts}
            for candidate, metrics in zip(candidates, evaluations, strict=True)
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".evaluation-", dir=output.parent) as temporary:
        bundle = Path(temporary) / "result"
        bundle.mkdir()
        for name, payload in (("evaluation.json", report), ("feedback.json", feedback)):
            (bundle / name).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
            )
        bundle.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", action="append", type=Path, required=True, help="P3 directory or mask_report.json. Repeat for each candidate.")
    parser.add_argument("--gate-dir", type=Path, default=DEFAULT_DATA_DIR / "gate")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Shared parent checkpoint when not recorded by the candidates")
    parser.add_argument("--parent-masks", type=Path, help="Parent mask file when not recorded by the candidates")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ppl-tokens", type=int, default=32768)
    parser.add_argument("--questions-per-task", type=int, default=256)
    parser.add_argument("--context-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    report = run(
        [_read_candidate(path) for path in args.candidate], args.gate_dir, args.output_dir,
        checkpoint_override=args.checkpoint, parent_masks=args.parent_masks, device=args.device,
        ppl_tokens=args.ppl_tokens, questions_per_task=args.questions_per_task,
        context_length=args.context_length, batch_size=args.batch_size,
    )
    print(json.dumps({"output": str(args.output_dir.resolve()), "selected_candidate": report["selected_candidate"]}))


if __name__ == "__main__":
    main()

