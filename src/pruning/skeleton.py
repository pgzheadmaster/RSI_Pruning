"""Run and trace one fixed Observe-to-Evaluation pass on a local checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch

from diagnosis import importance, sensitivity
from diagnosis.information import capture_modules
from observe import inspect_structure

from . import allocation, evaluation, grouping, mask
from .benchmark_data import DEFAULT_DATA_DIR, sha256, verify_gate
from .gate_metrics import GateMetrics


CALIBRATION = """A bicycle repair shop records which parts were replaced before returning each bicycle.
A ceramics studio labels the shelves so finished bowls can cool away from wet clay.
A theater crew tests the microphones before the audience enters the hall.
A neighborhood garden tracks which beds were watered on the morning shift.
"""
IMPORTANCE_EXPRESSION = "W.abs() * input_l2"
SENSITIVITY_REPLY = """<sensitivity>
scores = torch.tensor([
    (S.sort(dim=1).values[:, :int(rate * S.shape[1])].square().sum()
     / (S.square().sum() + 1e-12)).item()
    for rate in rates
])
</sensitivity>
<basis>Estimate the fraction of squared D1 score mass at the bottom of each row.</basis>"""
ALLOCATION_REPLY = """<allocation>
total = sum(weight_counts.values())
allocation = {name: target_pruned * weight_counts[name] // total for name in modules}
order = sorted(modules, key=lambda name: (-(target_pruned * weight_counts[name] % total), name))
for name in order[:target_pruned - sum(allocation.values())]:
    allocation[name] = allocation[name] + 1
</allocation>
<basis>Allocate the cumulative budget proportional to each matrix size with largest remainders.</basis>"""
GROUP_INSPECTION = """<inspect module="0">
def inspect(api, module):
    means = api.importance(module).float().mean(dim=1)
    return {"row_mean_min": means.min().item(), "row_mean_max": means.max().item()}
</inspect>"""
GROUPING_REPLY = """<grouping>
groups = [{"slice": [row, row + 1, 0, cols]} for row in range(rows)]
base = prune_count // rows
remainder = prune_count % rows
group_budgets = [base + int(row < remainder) for row in range(rows)]
</grouping>
<basis>Use each output row as a comparison group and split the integer budget across rows.</basis>"""


class RunTrace:
    """Write chronological stage boundaries and results to a line-oriented log."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.stage_logs = path.parent / "logs"
        self.stage_logs.mkdir(exist_ok=True)

    def event(self, stage: str, status: str, **details) -> None:
        row = {
            "time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "stage": stage, "status": status, **details,
        }
        line = json.dumps(row, ensure_ascii=False, allow_nan=False)
        for target in (self.path, self.stage_logs / f"{stage.lower()}.jsonl"):
            with target.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
        print(line, flush=True)

    def record_replies(self, stage, generate, *, prefix="", scope=None):
        folder = self.path.parent / "raw_replies" / stage.lower()
        if scope is not None:
            folder /= scope
        turn = 0

        def call(messages):
            nonlocal turn
            turn += 1
            if turn > 1:
                self.event(f"{stage}.feedback", "ok", turn=turn - 1, scope=scope, feedback=messages[-1]["content"])
            reply = generate(messages)
            if prefix and not reply.startswith(prefix):
                raise RuntimeError("The editor response is missing its supplied prefix.")
            body = reply[len(prefix):]
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"turn-{turn:03}.txt"
            path.write_bytes(body.encode("utf-8"))
            self.event(
                f"{stage}.reply", "ok", scope=scope, turn=turn, file=str(path),
                characters=len(body), assistant_prefix=prefix,
            )
            return reply

        return call

    @contextmanager
    def step(self, stage: str, **inputs):
        started = perf_counter()
        self.event(stage, "start", **inputs)
        result = {}
        try:
            yield result
        except BaseException as error:
            self.event(
                stage, "error", elapsed_seconds=round(perf_counter() - started, 3),
                error_type=type(error).__name__, error=str(error),
            )
            raise
        self.event(stage, "ok", elapsed_seconds=round(perf_counter() - started, 3), **result)

    def measure_metric(self, name, metric):
        with self.step(f"V1.{name}") as log:
            result = metric()
            log.update(result)
        return result


def _targets(structure: dict, requested: tuple[str, ...]) -> list[str]:
    if requested:
        return list(requested)
    chosen = []
    kinds = set()
    for block in structure["blocks"]:
        options = [item for item in block["modules"] if item["type"] == "Linear" and item["weight_shape"]]
        if not options:
            continue
        options.sort(key=lambda item: (math.prod(item["weight_shape"]), item["name"]))
        item = next((item for item in options if item["name"].split(".")[-1] not in kinds), options[0])
        name = item["name"]
        chosen.append(name)
        kinds.add(name.split(".")[-1])
        if len(chosen) == 2:
            return chosen
    if not chosen:
        raise ValueError("No Linear was found in the observed text backbone.")
    return chosen


def _observe(model, tokenizer, gate, output, trace, requested, calibration):
    with trace.step("Observe.structure") as log:
        structure = inspect_structure(model)
        modules = _targets(structure, requested)
        log.update(block_path=structure["block_path"], block_count=structure["block_count"], targets=modules)

    with trace.step("Observe.calibration", max_length=128) as log:
        if calibration is not None and calibration.resolve(strict=True).is_relative_to(gate):
            raise ValueError("Calibration must be independent of the evaluation Gate.")
        text = CALIBRATION if calibration is None else calibration.read_text(encoding="utf-8")
        texts = [line.strip() for line in text.splitlines() if line.strip()]
        if not texts:
            raise ValueError("Calibration text is empty.")
        file = output / "calibration.txt"
        file.write_text("\n".join(texts) + "\n", encoding="utf-8")
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokens = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        log.update(
            path=str(file), samples=len(texts), valid_tokens=int(tokens["attention_mask"].sum().item()),
            source="scripted text" if calibration is None else str(calibration.resolve()),
        )

    with trace.step("Observe.capture", targets=modules) as log:
        batch = {"input_ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"], "use_cache": False}
        snapshots = capture_modules(model, batch, modules)
        for item in snapshots:
            name = item["module"]
            trace.event(
                "Observe.weights", "ok", module=name, shape=list(item["weight"].shape),
                dtype=str(item["weight"].dtype), weight_count=item["weight"].numel(),
            )
            trace.event(
                "Observe.activations", "ok", module=name, valid_tokens=int(item["token_mask"].sum().item()),
                calls=len(item["captures"]), input_shape=list(item["captures"][0]["input"].shape),
                output_shape=list(item["captures"][0]["output"].shape), dtype=str(item["captures"][0]["input"].dtype),
            )
        log["observed_modules"] = len(snapshots)
    return snapshots, file


def _diagnose(snapshots, output, trace, checkpoint, calibration, sparsity, reply_for, live_editor):
    scores = {}
    programs = {}
    program_records = {}
    score_records = {}
    for index, item in enumerate(snapshots):
        name = item["module"]
        result_dir = output / "d1" / f"module-{index + 1:02}"
        with trace.step("D1", module=name) as log:
            generate = reply_for(
                "D1", lambda _: f"scores = {IMPORTANCE_EXPRESSION}", max_new_tokens=192,
                prefix="scores = ", scope=result_dir.name,
            )
            history = []

            def respond(messages):
                reply = generate([*messages, *history])
                history.append({"role": "assistant", "content": reply})
                return reply

            turns = 3 if live_editor else 1
            for turn in range(1, turns + 1):
                try:
                    report = importance.run_session(
                        respond, item, result_dir, allow_wanda=live_editor,
                        provenance={"checkpoint": str(checkpoint), "calibration_file": str(calibration)},
                    )
                    break
                except (ValueError, SyntaxError) as error:
                    trace.event("D1.validation", "rejected", module=name, turn=turn, reason=str(error))
                    if turn == turns or not history or history[-1]["role"] != "assistant":
                        raise
                    history.append({
                        "role": "user",
                        "content": (
                            f"Validation failed: {error} Unsqueeze alone creates a size-one axis. "
                            "Return a full W-shaped matrix by multiplying the channel factors elementwise "
                            "with W.abs(), or use any other expression that keeps both dimensions of W. "
                            "W.abs() * input_l2 is an example of a valid output shape."
                        ),
                    })
            code = result_dir / "importance.py"
            score = result_dir / "scores.pt"
            programs[name] = code.read_text(encoding="utf-8")
            scores[name] = torch.load(score, map_location="cpu", weights_only=True)
            program_records[name] = {"path": str(code), "sha256": sha256(code)}
            score_records[name] = {"path": str(score), "sha256": sha256(score)}
            log.update(
                module=name, expression=report["expression"], validation=report["validation"], report=str(result_dir / "report.json"),
                program=str(code), scores=str(score),
            )
    d2_dir = output / "d2"
    with trace.step("D2", inputs="D1 scores and Observe", target_sparsity=float(sparsity)) as log:
        report = sensitivity.run_session(
            reply_for("D2", lambda _: SENSITIVITY_REPLY, max_new_tokens=640),
            [{**item, "importance": scores[item["module"]]} for item in snapshots],
            d2_dir, candidate_id=output.name, d1_programs=programs, target_sparsity=float(sparsity),
            turns=4, max_probes=1,
            provenance={
                "checkpoint": str(checkpoint), "calibration_file": str(calibration),
                "calibration_sha256": sha256(calibration), "max_length": 128,
                "d1_programs": program_records, "d1_scores": score_records,
            },
        )
        log.update(
            expression=report["expression"], basis=report["sensitivity_analysis"],
            results=report["sensitivity_scores"], report=str(d2_dir / "report.json"),
        )
    return report, scores


def _program(snapshots, diagnosis, scores, output, trace, checkpoint, sparsity, reply_for):
    observations = {item["module"]: item for item in snapshots}
    parent_source = {"checkpoint": str(checkpoint), "diagnosis_result": str(output / "d2")}
    p1_dir = output / "p1"
    with trace.step("P1", target_sparsity=sparsity) as log:
        allocated = allocation.run_session(
            reply_for("P1", lambda _: ALLOCATION_REPLY, max_new_tokens=800, prefix="<allocation>\n"),
            diagnosis, scores, p1_dir, target_sparsity=sparsity,
            observations=observations, turns=3, provenance=parent_source,
            d2_program=(output / "d2" / "sensitivity.py").read_text(encoding="utf-8"),
        )
        log.update(
            total_weights=allocated["total_weights"], target_pruned=allocated["target_pruned"],
            modules=allocated["modules"], basis=allocated["allocation_analysis"], report=str(p1_dir / "allocation.json"),
        )
    p1_file = p1_dir / "allocation.json"
    provenance = {**parent_source, "allocation_result": str(p1_file), "allocation_sha256": sha256(p1_file)}
    p2_dir = output / "p2"
    with trace.step("P2", additional=allocated["target_pruned"]) as log:
        replies = iter((GROUP_INSPECTION, GROUPING_REPLY))
        grouped = grouping.run_session(
            reply_for("P2", lambda _: next(replies), max_new_tokens=900),
            allocated, diagnosis, scores, p2_dir,
            observations=observations, provenance=provenance, turns=4, max_inspections=1,
            allocation_program=(p1_dir / "allocate_sparsity.py").read_text(encoding="utf-8"),
        )
        for item in grouped["inspections"]:
            trace.event("P2.inspect", "ok", module=item["module"], result=item["observation"])
        log.update(
            report=str(p2_dir / "grouping_config.json"), basis=grouped["grouping_analysis"],
            modules={
                name: {
                    "groups": len(item["groups"]), "budget": sum(item["group_budgets"]),
                    "min_group_budget": min(item["group_budgets"]), "max_group_budget": max(item["group_budgets"]),
                }
                for name, item in grouped["modules"].items()
            },
        )

    p2_file = p2_dir / "grouping_config.json"
    p3_dir = output / "p3"
    with trace.step("P3", rule="lowest D1 scores within each group, row-major ties") as log:
        report = mask.run(
            grouped, allocated, diagnosis, scores.__getitem__, p3_dir,
            provenance={**provenance, "grouping_result": str(p2_file), "grouping_sha256": sha256(p2_file)},
        )
        log.update(
            pruned=report["pruned"], total_weights=report["total_weights"], mask_dtype="torch.bool",
            modules=report["modules"], masks=str(p3_dir / report["mask_file"]),
            report=str(p3_dir / "mask_report.json"),
        )
    return p3_dir


def _evaluate(model, tokenizer, p3_dir, gate, output, trace, ppl_tokens, questions_per_task, checkpoint, mode):
    with trace.step("V1.prepare", ppl_tokens=ppl_tokens, questions_per_task=questions_per_task) as log:
        manifest = verify_gate(gate)
        plan = evaluation._read_candidate(p3_dir)
        weights = evaluation._weights(model, plan.modules)
        masks = evaluation._read_masks(plan, {})
        scorer = GateMetrics(
            model, tokenizer, gate, ppl_tokens=ppl_tokens, questions_per_task=questions_per_task,
            context_length=512, batch_size=2,
        )
        log.update(split=manifest["split"], pruned=plan.target_pruned, truncated_questions=scorer.truncated)

    with trace.step("V1", data="fixed Gate", evaluation="temporarily applied mask") as log:
        originals = {name: weight.detach().cpu().clone() for name, weight in weights.items()}
        with evaluation.temporary_masks(weights, masks):
            metrics = scorer.score(measure=trace.measure_metric)
        if any(not torch.equal(weight.detach().cpu(), originals[name]) for name, weight in weights.items()):
            raise RuntimeError("The evaluation failed to restore the parent weights.")
        log.update(parent_restored=True, **metrics)
    trace.event("V2", "skipped", reason="single path")

    report = {
        "mode": mode, "checkpoint": str(checkpoint), "pruned": plan.target_pruned,
        "gate_manifest_sha256": sha256(gate / "manifest.json"),
        "settings": {"ppl_tokens": ppl_tokens, "questions_per_task": questions_per_task, "context_length": 512},
        "artifacts": plan.artifacts, **metrics,
    }
    destination = output / "evaluation"
    with trace.step("V3") as log:
        with tempfile.TemporaryDirectory(prefix=".evaluation-", dir=output) as work:
            bundle = Path(work) / "evaluation"
            bundle.mkdir()
            feedback = {"mode": mode, **metrics}
            for name, payload in (("evaluation.json", report), ("feedback.json", feedback)):
                (bundle / name).write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
                )
            bundle.rename(destination)
        log.update(report=str(destination / "evaluation.json"), feedback=str(destination / "feedback.json"))
    return report


def run(
    checkpoint: Path, gate: Path, output: Path, *,
    device: str = "cuda:0", target_sparsity: str = "0.1", targets: tuple[str, ...] = (),
    calibration: Path | None = None, ppl_tokens: int = 256, questions_per_task: int = 2, live_editor: bool = False,
) -> dict:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    trace = RunTrace(output / "run.log")
    mode = "live_single_path" if live_editor else "scripted_single_path"
    with trace.step("Run", mode=mode, output=str(output)) as log:
        with trace.step("Observe.load", checkpoint=str(checkpoint), device=device) as load_log:
            checkpoint = checkpoint.resolve(strict=True)
            gate = gate.resolve(strict=True)
            model, tokenizer = evaluation._load_model(checkpoint, device)
            load_log.update(model=type(model).__name__, device=str(model.get_input_embeddings().weight.device))
        def reply_for(stage, fixed, *, max_new_tokens, prefix="", scope=None):
            if not live_editor:
                return fixed
            def ask(messages):
                return importance._generate(
                    model, tokenizer, messages, max_new_tokens=max_new_tokens, assistant_prefix=prefix,
                )
            return trace.record_replies(stage, ask, prefix=prefix, scope=scope)

        snapshots, calibration_file = _observe(model, tokenizer, gate, output, trace, targets, calibration)
        diagnosis, scores = _diagnose(snapshots, output, trace, checkpoint, calibration_file, target_sparsity, reply_for, live_editor)
        p3_dir = _program(snapshots, diagnosis, scores, output, trace, checkpoint, target_sparsity, reply_for)
        report = _evaluate(model, tokenizer, p3_dir, gate, output, trace, ppl_tokens, questions_per_task, checkpoint, mode)
        log.update(pruned=report["pruned"], ppl=report["wikitext2"]["ppl"], report=str(output / "evaluation/evaluation.json"))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gate-dir", type=Path, default=DEFAULT_DATA_DIR / "gate")
    parser.add_argument("--target", action="append", default=[], help="Linear name. By default choose two small Linears in different blocks.")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--target-sparsity", default="0.1")
    parser.add_argument("--ppl-tokens", type=int, default=256)
    parser.add_argument("--questions-per-task", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--live-editor", action="store_true", help="Use the loaded model for D1, D2, P1 and P2 while preserving every raw reply.")
    args = parser.parse_args()
    run(
        args.checkpoint, args.gate_dir, args.output_dir, device=args.device, target_sparsity=args.target_sparsity,
        targets=tuple(args.target), calibration=args.calibration, ppl_tokens=args.ppl_tokens,
        questions_per_task=args.questions_per_task, live_editor=args.live_editor,
    )


if __name__ == "__main__":
    main()

