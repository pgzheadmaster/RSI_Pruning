"""Run one evidence-driven editing path and matched Ornith baseline evaluations."""

from __future__ import annotations

import argparse
import ast
from decimal import Decimal
import gc
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from textwrap import indent
from time import perf_counter

import numpy as np
import torch
from torch import nn

from diagnosis.editor_session import run_editor_session
from diagnosis.examples import WANDA
from diagnosis.importance import _unfence
from diagnosis.importance_observed import _make_program, _observations
from diagnosis.observe_tools import ObservationTools
from diagnosis.sensitivity import _submission as sensitivity_submission
from diagnosis.validator import _compile_program

from .allocation import _ALLOCATION_TEMPLATE, _submission as allocation_submission, _validate_counts
from .benchmark_data import sha256, verify_gate
from .evaluation import _load_model
from .gate_metrics import GateMetrics
from .grouping import _GROUPING_TEMPLATE, _submission as grouping_submission
from .grouping_probe import DiagnosisProbe, GroupingProbe, WANDA_EXPRESSION, activation_relationships
from .live_programs import _proportional_counts, read_json, write_json
from .p2_round import prepare_candidates
from .packed import PackedParent
from .sensitivity_audit import PROBE_TOOL, audit_submission, explored_modules, revision_feedback, sensitivity_records


SENSITIVITY_TEMPLATE = """def sensitivity(api, module, rates):
    W = api.weight(module).float()
    S = api.importance(module)
    module_info = api.structure(module)
    input_l2 = module_info["input_l2"].unsqueeze(0)
    output_l2 = module_info["output_l2"].unsqueeze(1)
    context = api.context(module)
    scores = {expression}
    return scores
"""
AUDITED_SENSITIVITY_TEMPLATE = SENSITIVITY_TEMPLATE.replace(
    '    scores = {expression}', '    M = api.parent_mask(module)\n    r = context["reference_rate_of_remaining"]\n'
    '    scores = {expression}'
)

EVIDENCE_TASK = """You are the current Ornith checkpoint, designing how to prune its own text-backbone Linears. All tools expose this same frozen parent and C4 train data. Choose what to inspect, use actual evidence in your decision, and state what it supports in a short <basis>...</basis> block. Cite tool evidence IDs exactly when you use them. Gate questions and labels are never inputs to editing. The final response only has the requested code and basis blocks."""

EDITOR_OPTIONS = {
    "max_turns": 14, "max_new_tokens": 8192, "max_generated_tokens": 24576,
    "timeout_seconds": 3600, "enable_thinking": False,
}
REPAIR_EDITOR_OPTIONS = {**EDITOR_OPTIONS, "enable_thinking": True, "submission_reserve": 4096}
PRIORITY_TEMPLATE = _ALLOCATION_TEMPLATE.replace(
    '    pruning_history = context["pruning_history"]\n', ""
).replace("return allocation", "return priority")


def module_tool(name, description, records):
    schema = {"type": "function", "function": {"name": name, "description": description,
        "parameters": {"type": "object", "properties": {"module": {"type": "string"}},
                       "required": ["module"], "additionalProperties": False}}}

    def lookup(module):
        if module not in records:
            raise ValueError(f"Unknown observed module: {module!r}. Use list_modules for exact names.")
        return {"module": module, "result": records[module]}

    return schema, lookup


def sensitivity_profile_tool(records, rate, modules):
    by_projection = {}
    for name, result in records.items():
        score = result
        if isinstance(result, list):
            point = min(result, key=lambda item: abs(item["sparsity"] - rate))
            score = point["score"]
        projection = ".".join(name.rsplit(".", 2)[-2:])
        by_projection.setdefault(projection, []).append((score, modules[name]["weight_count"]))
    profile = {}
    for projection, entries in sorted(by_projection.items()):
        scores, counts = zip(*entries)
        profile[projection] = {"modules": len(entries), "weights": sum(counts),
                               "min": min(scores), "median": median(scores), "max": max(scores)}
    schema = {"type": "function", "function": {
        "name": "get_sensitivity_profile",
        "description": "Summarize all measured D2 scores by projection type at the current target sparsity.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    }}

    def lookup():
        return {"target_sparsity": rate, "by_projection": profile}

    return schema, lookup


def run_worker(stage, config, folder, timeout):
    config_path = folder / f"{stage}_input.json"
    write_json(config_path, config)
    status = folder / ("masks.json" if stage == "p3" else "result.json")
    if status.exists():
        status.unlink()
    with (folder / "worker.log").open("w+", encoding="utf-8") as log:
        command = [sys.executable, "-m", "pruning.live_programs", stage, str(config_path), str(folder)]
        try:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout,
                                    env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"})
        except subprocess.TimeoutExpired as error:
            raise ValueError(f"{stage} evaluation exceeded {timeout} seconds.") from error
        if result.returncode:
            log.seek(0)
            lines = log.read().strip().splitlines()
            raise ValueError(lines[-1][:1000] if lines else f"Worker exited {result.returncode}.")
    return read_json(status)


def parse_d1(reply):
    formula = re.search(r"<importance>([\s\S]*?)</importance>", reply, re.I)
    basis = re.search(r"<basis>([\s\S]*?)</basis>", reply, re.I)
    if not formula or not basis or not basis.group(1).strip():
        raise ValueError("Return <importance>scores = one expression</importance> and a short <basis> block.")
    _, program = _make_program(formula.group(1))
    return program, basis.group(1).strip()


def parse_d2(reply, *, audited=False):
    parsed = sensitivity_submission(reply)
    if not parsed:
        raise ValueError("Submit <sensitivity>scores = one expression</sensitivity> with a <basis> block.")
    expression, basis = parsed
    template = AUDITED_SENSITIVITY_TEMPLATE if audited else SENSITIVITY_TEMPLATE
    return template.format(expression=expression), basis


def parse_algorithm(reply, tag, entry, fragment_parser, template):
    block = re.search(rf"<{tag}>([\s\S]*?)</{tag}>", reply, re.I)
    basis = re.search(r"<basis>([\s\S]*?)</basis>", reply, re.I)
    if block and basis and basis.group(1).strip():
        source = _unfence(block.group(1))
        if re.match(rf"def\s+{entry}\s*\(", source):
            tree = ast.parse(source)
            if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
                raise ValueError(f"Supply the algorithm statements or one complete {entry} function.")
            _compile_program(source, entry)
            return source + "\n", basis.group(1).strip()
    body, why = fragment_parser(reply)
    return template.replace("<ALGORITHM>", indent(body, "    ")), why


def stage_session(model, tokenizer, stage, folder, spec, task, tools, parse, *, timeout, options=EDITOR_OPTIONS,
                  require_d1_evidence=True, min_damage_probes=0, prior_evidence=None):
    folder.mkdir(parents=True, exist_ok=True)
    report_path = folder / "report.json"
    if report_path.is_file():
        return read_json(report_path)
    previous = folder / "resume_evidence.json"
    evidence = list(prior_evidence) if prior_evidence is not None else (
        read_json(previous) if previous.is_file() else []
    )
    if evidence:
        spec = {**spec, "context": {**spec["context"], "previous_tool_results": evidence.copy()}}
    prefix = stage + "-obs"
    program_path = folder / {"d1": "importance.py", "d2": "sensitivity.py", "p1": "allocate_sparsity.py",
                             "p2": "construct_groups.py"}[stage]
    messages = [
        {"role": "system", "content": EVIDENCE_TASK + "\n\n" + task},
        {"role": "user", "content": json.dumps(spec["context"], ensure_ascii=False)},
    ]

    def accept(reply):
        code, basis = parse(reply)
        evidence_ids = [item["evidence_id"] for item in evidence]
        exact_ids = set(re.findall(rf"\b{prefix}:\d+\b", basis))
        cited = [identity for identity in evidence_ids if identity in exact_ids]
        if stage == "d1" and require_d1_evidence and not any(
            item["tool"] != "list_modules" and item["evidence_id"] in exact_ids for item in evidence
        ):
            raise ValueError("Ground your D1 basis in a real tool result. Cite its evidence_id verbatim in <basis>.")
        if min_damage_probes:
            probes = [item for item in evidence if item["tool"] == PROBE_TOOL]
            if len({item["arguments"]["module"] for item in probes}) < min_damage_probes:
                raise ValueError(f"Use {PROBE_TOOL} on at least {min_damage_probes} distinct Linears before submission.")
            if not any(item["evidence_id"] in exact_ids for item in probes):
                raise ValueError("Cite a real damage probe evidence ID in your design basis.")
        if stage == "p2":
            exact_ids = set(re.findall(r"\bp2-obs:\d+\b", basis))
            cited = [identity for identity in evidence_ids if identity in exact_ids]
            if not any(item["tool"] == "compare_grouping" and item["evidence_id"] in exact_ids
                       for item in evidence):
                raise ValueError("Call compare_grouping on a Linear, then cite the exact evidence_id from its result.")
        program_path.write_text(code, encoding="utf-8")
        print(stage.upper(), "checking model submission", flush=True)
        result = run_worker(stage, {**spec, "program": str(program_path)}, folder, timeout)
        return {**result, "basis": basis, "program": str(program_path), "program_sha256": sha256(program_path),
                "evidence": evidence, "cited_evidence_ids": cited}

    tag = {"d1": "importance", "d2": "sensitivity", "p1": "allocation", "p2": "grouping"}[stage]
    submission_tool = "submit_program"
    if min_damage_probes:
        code_help = "One Python assignment scores = scalar_expression returning one number for the whole Linear."
    elif stage in {"d1", "d2"}:
        code_help = "One Python assignment of the form scores = expression."
    else:
        code_help = "Only your Python statements to fill the fixed function."
    schema = {"type": "function", "function": {"name": submission_tool,
        "description": f"Finalize {tag} with your Python code and evidence basis.",
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": code_help},
            "basis": {"type": "string", "description": "Your short design explanation and evidence IDs."},
        }, "required": ["code", "basis"], "additionalProperties": False}}}

    def submit(code, basis):
        return accept(f"<{tag}>\n{code}\n</{tag}>\n<basis>{basis}</basis>")

    tools = {**tools, submission_tool: (schema, submit)}
    messages[0]["content"] += ("\nWhen ready, call submit_program with the code you wrote and its basis. "
                                "The fixed Python function is evaluated by the harness after submission.")

    replay = folder / "resume_submission.json"
    if replay.is_file():
        submitted = read_json(replay)
        arguments = submitted["arguments"]
        outcome = {"source_log": submitted["source_log"], "turn": submitted["turn"]}
        try:
            result = submit(**arguments)
        except (ValueError, SyntaxError, TypeError) as error:
            write_json(folder / "replay_validation.json", {**outcome, "status": "rejected", "error": str(error)})
            messages.extend([
                {"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "function": {"name": submission_tool, "arguments": arguments}}]},
                {"role": "tool", "content": json.dumps({"error": str(error), "action": "Revise your submitted code."})},
            ])
        else:
            result["generation_settings"] = {**options, "do_sample": False}
            result["replayed_submission"] = outcome
            write_json(folder / "replay_validation.json", {**outcome, "status": "accepted"})
            write_json(report_path, result)
            return result

    print(stage.upper(), "starting", folder, flush=True)
    result = run_editor_session(model, tokenizer, messages, tools, accept, folder,
                                evidence=evidence, evidence_prefix=prefix, submission_tool=submission_tool,
                                **options)
    result["generation_settings"] = {**options, "do_sample": False}
    write_json(report_path, result)
    print(stage.upper(), "accepted", len(evidence), "tool results", flush=True)
    return result


def module_config(rows):
    return {name: {"name": name, "weight_shape": row["weight_shape"],
                   "weight_count": math.prod(row["weight_shape"]), "parent_pruned": 0,
                   "parent_sparsity": 0.0, "layer_type": row["layer_type"], "block_index": row["block_index"],
                   "has_observation": True} for name, row in rows.items()}


def exact_budget(rate, total):
    return int(Decimal(str(rate)) * total)


def apply_masks(model, results):
    with torch.no_grad(), Path(results["packed_masks"]).open("rb") as binary:
        for name, meta in results["modules"].items():
            weight = model.get_submodule(name).weight
            if list(weight.shape) != meta["shape"]:
                raise ValueError(f"Mask weight shape differs for {name}.")
            binary.seek(meta["offset"])
            packed = np.frombuffer(binary.read(meta["bytes"]), dtype=np.uint8)
            keep = np.unpackbits(packed, count=weight.numel(), bitorder="little").reshape(meta["shape"])
            mask = torch.from_numpy(keep.view(np.bool_)).to(weight.device)
            weight.masked_fill_(~mask, 0)


def log_metric(name, metric):
    start = perf_counter()
    value = metric()
    print(name, value, round(perf_counter() - start, 2), flush=True)
    return value


def evaluate(model, tokenizer, args, folder, *, method, rate, total, pruning):
    verify_gate(args.gate)
    with torch.inference_mode():
        _, rows = _observations(args.observed)
        nonzero = sum(int(model.get_submodule(name).weight.count_nonzero()) for name in rows)
    pruning = {**pruning, "measured_zero_count": total - nonzero, "measured_sparsity": (total - nonzero) / total}
    parent = getattr(args, "parent", None)
    if parent:
        if total - nonzero != exact_budget(rate, total):
            raise ValueError(f"{method}: measured zeros do not match the recursive cumulative budget.")
        pruning.update(parent_mask_sha256=parent.digest, parent_pruned=parent.pruned,
                       newly_pruned=total - nonzero - parent.pruned)
    evaluator = GateMetrics(model, tokenizer, args.gate, ppl_tokens=args.ppl_tokens,
                            questions_per_task=args.questions_per_task, context_length=512, batch_size=8)
    metrics = evaluator.score(measure=log_metric)
    path = args.observed / "calibration_input_ids.pt"
    report = {"method": method, "target_sparsity": rate, "weights": total,
              "gate_sha256": sha256(args.gate / "manifest.json"), "calibration_sha256": sha256(path),
              "settings": {"ppl_tokens": args.ppl_tokens, "questions_per_task": args.questions_per_task,
                           "context_length": 512, "choice_scoring": "answer-letter log likelihood"},
              "checkpoint": str(args.checkpoint), "pruning": pruning, **metrics}
    write_json(folder / "evaluation.json", report)
    return report


def evaluate_p2_candidates(args, folder, spec, plans, rate, total):
    mask_index = folder / "result.json"
    masks = read_json(mask_index) if mask_index.is_file() else run_worker("candidate_masks", spec, folder, 3600)
    unique = {}
    results = {}
    for key in ("c0", "c1", "c2"):
        case = folder / key
        manifest = masks[key]
        digest = manifest["mask_sha256"]
        primary = unique.setdefault(digest, key)
        if primary == key:
            print(f"V for {key.upper()}", flush=True)
            eval_path = case / "evaluation.json"
            if not eval_path.is_file():
                model, tokenizer = _load_model(args.checkpoint, "cuda:0")
                apply_masks(model, manifest)
                pruning = {"target_pruned": spec["target_pruned"], "actual_pruned": manifest["pruned"],
                           "actual_sparsity": manifest["pruned"] / total, "mask_sha256": digest,
                           "mask_report": str(case / "masks.json")}
                evaluate(model, tokenizer, args, case, method=key, rate=rate, total=total, pruning=pruning)
                del model, tokenizer
                gc.collect()
                torch.cuda.empty_cache()
        else:
            print(f"{key.upper()} duplicates {primary.upper()}", flush=True)
            eval_path = Path(results[primary]["evaluation"])
        report = read_json(eval_path)
        if report["pruning"]["measured_zero_count"] != spec["target_pruned"]:
            raise ValueError(f"{key}: measured zeros do not match the shared P1 budget.")
        if not math.isfinite(report["wikitext2"]["ppl"]) or not math.isfinite(report["mean_accuracy"]):
            raise ValueError(f"{key}: the candidate did not produce finite evaluation metrics.")
        results[key] = {"evaluation": str(eval_path), "duplicate_of": primary if primary != key else None,
                        "mask_sha256": digest, "ppl": report["wikitext2"]["ppl"],
                        "mean_accuracy": report["mean_accuracy"],
                        "changed_modules": plans["candidates"][key]["changed_modules"],
                        "changed_weights": plans["candidates"][key]["changed_weights"]}
    representatives = list(unique.values())
    by_ppl = sorted(representatives, key=lambda key: (results[key]["ppl"], -results[key]["mean_accuracy"], key))
    by_accuracy = sorted(representatives, key=lambda key: (-results[key]["mean_accuracy"], results[key]["ppl"], key))
    write_json(folder / "selection.json", {"target_sparsity": rate, "unique_masks": len(unique),
               "winner": by_ppl[0], "ranking_by_ppl": by_ppl, "ranking_by_accuracy": by_accuracy,
               "rankings_differ": by_ppl != by_accuracy, "candidates": results})
    print(f"Selected {by_ppl[0].upper()} from {len(unique)} unique masks", flush=True)


def observed_spec(args, observation):
    report = observation.report
    modules = module_config(observation.rows)
    if args.parent:
        if set(modules) != set(args.parent.modules):
            raise ValueError("The parent does not cover the observed target set.")
        for name, info in modules.items():
            entry = args.parent.modules[name]
            if entry["shape"] != info["weight_shape"]:
                raise ValueError(f"{name}: parent geometry differs from the observation.")
            info.update(parent_pruned=entry["pruned"], parent_sparsity=entry["pruned"] / info["weight_count"])
    return {"observed": str(args.observed), "modules": modules,
            "parent_mask_manifest": str(args.parent.path) if args.parent else None,
            "context": {"checkpoint": report["checkpoint"], "block_count": report["block_count"],
                        "linear_count": report["observed_linears"], "calibration_samples": report["samples"],
                        "valid_tokens_per_linear": report["valid_tokens_per_linear"], "rates": args.rates,
                        "editor_parent_mask_sha256": args.parent.digest if args.parent else None,
                        "parent_pruned": args.parent.pruned if args.parent else 0,
                        "pruning_history": []}}


def audited_diagnosis(model, tokenizer, observed, spec, options, d1, d1_task, d1_tools, output):
    folder = output / "d2"
    folder.mkdir(exist_ok=True)
    fingerprints = {"parent_mask_sha256": observed.parent.digest, "calibration_sha256": observed.calibration_sha256}
    path = folder / "activation_relationships.json"
    if not path.is_file():
        print("D2 collecting C4 input correlation summaries", flush=True)
        write_json(path, {**fingerprints, **activation_relationships(observed, model, spec["modules"])})
    relationships = read_json(path)
    if any(relationships[key] != digest for key, digest in fingerprints.items()):
        raise ValueError("D2 activation summaries belong to a different parent or calibration.")
    for name, info in spec["modules"].items():
        info["activation_relationships"] = relationships["modules"][name]
    rate = spec["context"]["reference_rate_of_remaining"]
    options = {
        **options, "submission_evidence_tool": PROBE_TOOL, "submission_evidence_minimum": 3,
        "submission_reminder": ("Submit the D2 pruning-damage estimator now. Return ONE number per module via "
                                "scores = scalar_expression, for example a ratio of two scalar sums. "
                                "W.abs() * input_l2 has matrix shape and is not a D2 result. Cite a damage probe."),
    }
    excluded, prior_evidence, feedback = set(), None, None
    revised_d1 = revised_d2 = False
    probe = None
    path = folder / "report.json"
    if path.is_file() and "audit" not in read_json(path):
        raise ValueError("Use a new output directory for the audited D2 workflow.")
    for attempt in range(1, 4):
        context = {**spec["context"], "d1_program_sha256": d1["program_sha256"]}
        d1_source = Path(d1["program"]).read_text()
        diagnostics = {"importance_source": d1_source, "modules": spec["modules"], "d2_trial_rate": rate}
        if probe is None:
            probe = DiagnosisProbe(observed, model, observed._work, diagnostics, default_rate=rate)
        attempt_dir = folder / f"attempt-{attempt}"
        saved_evidence = attempt_dir / "resume_evidence.json"
        if prior_evidence is None and saved_evidence.is_file():
            prior_evidence = read_json(saved_evidence)
            for item in prior_evidence:
                if item["tool"] == PROBE_TOOL:
                    probe.results[item["arguments"]["module"], rate] = item["result"]
            probe.attempts = len(probe.results)
        tools = observed.tools(grouping_inputs=diagnostics)
        tools[PROBE_TOOL] = probe.tool(PROBE_TOOL)
        tools["get_importance_summary"] = module_tool("get_importance_summary", "Read actual D1 score statistics.", d1["scores"])
        if feedback is not None:
            context["previous_submission_audit"] = feedback
        current = {**spec, "context": context, "importance": d1["program"], "d2_damage_model": True}
        proposed = stage_session(
            model, tokenizer, "d2", attempt_dir, current,
            "Predict a comparable, finite nonnegative scalar for each Linear: its relative squared output "
            "reconstruction damage when the current D1 scores prune a fixed fraction r of remaining weights "
            "within each row. Higher damage means more protection. Use the current sparse weights and keep mask M. "
            "Probe three or four distinct Linears using probe_unstructured_damage(module), omitting the rate to use r. "
            "Choose varied layers or projections, and use the returned overall damage to guide the formula. "
            "P95/P99 and row sparsity describe risk. Cite at least one actual probe evidence ID in <basis>. "
            "inspect can read S, and module_info['activation_relationships'] summarizes a sampled input covariance. "
            "In your formula api.trial_mask(module) can obtain the fixed row-wise boolean keep mask. "
            "M & ~api.trial_mask(module) identifies exactly the newly deleted positions. For instance, "
            "the independent-channel squared error proxy uses W.square() * input_l2.square() on those positions "
            "and normalizes by output_l2.square().sum(). This can be written as scores = "
            "torch.where(M & ~api.trial_mask(module), W.square() * input_l2.square(), 0).sum() "
            "/ output_l2.square().sum().clamp_min(1e-12). You may design a different estimator. "
            "The D1 ranking is invariant to positive scaling; estimate damage from the resulting selection and "
            "activation or weight information. The final harness checks held-out modules and scaling. "
            "Submit one expression scores = ... returning one scalar (never a full matrix or a vector). "
            "Available fixed function:\n" + AUDITED_SENSITIVITY_TEMPLATE,
            tools, lambda reply: parse_d2(reply, audited=True), timeout=900, options=options,
            min_damage_probes=3, prior_evidence=prior_evidence,
        )
        # Preserve the exploration cap on resumption, and let a revision reuse its real probe evidence.
        prior_evidence = proposed["evidence"]
        for item in prior_evidence:
            if item["tool"] == PROBE_TOOL:
                module = item["arguments"]["module"]
                key = (module, rate)
                if key not in probe.results:
                    probe.results[key] = item["result"]
                    probe.attempts += 1
        excluded.update(explored_modules(d1["evidence"]))
        audit = audit_submission(attempt_dir, current, proposed, probe, run_worker, excluded)
        excluded.update(audit["heldout_modules"])
        excluded.update(audit["exploration_modules"])
        if audit["recommend_d1_revision"] and not revised_d1:
            print("D2 audit flags high D1 mask damage versus Wanda; reopening D1 once", flush=True)
            revision = revision_feedback(audit)
            d1 = stage_session(
                model, tokenizer, "d1", output / "d1" / "revision",
                {**spec, "context": {**spec["context"], "previous_d1_program": d1_source,
                                     "measured_damage_on_matching_row_masks": revision["heldout_modules"]}},
                d1_task + "\nReview the paired D1/Wanda measurements. This is your one D1 revision.",
                d1_tools, parse_d1, timeout=900, options=REPAIR_EDITOR_OPTIONS, require_d1_evidence=False,
            )
            modified = d1["program_sha256"] != sha256(Path(current["importance"]))
            revised_d1 = True
            if modified:
                probe, prior_evidence, feedback = None, None, None
                continue
        if audit["passed"]:
            accepted = {**proposed, "audit": audit, "audit_attempt": attempt, "d1_program": d1["program"],
                        "d1_program_sha256": d1["program_sha256"], "revised_d1": revised_d1, "revised_d2": revised_d2,
                        "sensitivity_records": sensitivity_records(proposed, audit, rate)}
            write_json(path, accepted)
            write_json(folder / "status.json", {"state": "passed", "attempt": attempt})
            return d1, accepted
        if revised_d2:
            break
        revised_d2 = True
        feedback = {**revision_feedback(audit), "previous_program": Path(proposed["program"]).read_text(),
                    "instruction": "Revise the D2 expression once. Existing exploration evidence is still valid."}
        print("D2 received its one revision after held-out validation", flush=True)
    write_json(folder / "status.json", {"state": "failed", "attempt": attempt, "failures": audit["failures"]})
    raise RuntimeError("D2 failed its held-out audit after one D2 revision; see d2/attempt-*/audit.json.")


def live_rsi(args):
    model, tokenizer = _load_model(args.checkpoint, "cuda:0")
    if args.parent:
        args.parent.apply(model)
        print(f"Editor loaded with its own sparse parent mask {args.parent.digest}", flush=True)
    observed = ObservationTools(model, args.observed, args.output / "inspect")
    spec = observed_spec(args, observed)
    tools = observed.tools()
    options = REPAIR_EDITOR_OPTIONS if args.recursive_repair else EDITOR_OPTIONS
    d1_help = ""
    if args.recursive_repair:
        target = args.rates[0]
        parent_rate = args.parent.pruned / sum(info["weight_count"] for info in spec["modules"].values())
        additional_rate = (target - parent_rate) / (1 - parent_rate)
        spec["context"].update(parent_sparsity=parent_rate, target_sparsity=target,
                               reference_rate_of_remaining=additional_rate)
        d1_probe = DiagnosisProbe(observed, model, observed._work, spec, default_rate=additional_rate)
        tools["compare_importance"] = d1_probe.tool("compare_importance")
        d1_help = ("Optional: compare_importance(module, expression) compares your formula with Wanda on the same "
                   "current parent, row budgets and C4 data. Use the observation to support your choice. "
                   "Aim to inspect promptly, then submit a concise formula. ")
    d1_task = (
        "Define one finite high-means-keep score for every element of W. "
        "Submit <importance>scores = expression</importance>. Available CPU tensor variables are W [out,in], "
        "input_l2 [1,in], output_l2 [out,1], module_info and torch. Raw observations can inform the formula. "
        "Use only the listed variables in executable code. In the basis explain which inputs support the choice "
        "and how increasing the chosen importance signal changes the score. " + d1_help + WANDA
    )
    d1 = stage_session(model, tokenizer, "d1", args.output / "d1", spec, d1_task,
                       tools, parse_d1, timeout=900, options=options, require_d1_evidence=not args.recursive_repair)
    spec["rates"] = args.rates
    d2 = None
    if args.recursive_repair:
        d1, d2 = audited_diagnosis(model, tokenizer, observed, spec, options, d1, d1_task, tools, args.output)
    tools.pop("compare_importance", None)
    tools["get_importance_summary"] = module_tool("get_importance_summary", "Read actual D1 score statistics for a module.", d1["scores"])
    context = {**spec["context"], "d1_program": Path(d1["program"]).read_text(), "d1_basis": d1["basis"]}
    spec["context"] = context
    spec["importance"] = d1["program"]
    diagnostics = {"importance_source": context["d1_program"], "modules": spec["modules"]}
    if d2 is not None:
        tools["inspect"] = observed.tools(grouping_inputs=diagnostics)["inspect"]
    else:
        d2 = stage_session(model, tokenizer, "d2", args.output / "d2", spec,
            "Diagnose module pruning sensitivity. Choose what to inspect, and submit <sensitivity>scores = expression</sensitivity> "
            "with a <basis>. Use a finite scalar or a 1-D vector aligned to rates; higher means more sensitive. "
            "Scores describe the whole module and must be comparable between modules. W, S, and any broadcast "
            "products involving W are matrices. Before returning a matrix expression, explicitly reduce it to "
            "one number or a float (for example matrix.mean() or matrix.sum()). Choose your own diagnostic and "
            "reduction. A matrix or one score per weight is invalid for D2. "
            "Available fixed function:\n" + SENSITIVITY_TEMPLATE,
            tools, parse_d2, timeout=900, options=options)
    if args.diagnose_only:
        return

    tools["get_sensitivity"] = module_tool("get_sensitivity", "Read D2's predicted damage and any audit fields.",
                                           d2.get("sensitivity_records", d2["scores"]))
    for name, info in spec["modules"].items():
        info["sensitivity"] = d2["scores"][name]
        if "sensitivity_records" in d2:
            info["sensitivity_validation"] = d2["sensitivity_records"][name]
    total = sum(info["weight_count"] for info in spec["modules"].values())
    used_model_for_evaluation = False
    for rate in args.rates:
        folder = args.output / f"s{int(rate * 100):02d}"
        folder.mkdir(exist_ok=True)
        if (folder / "evaluation.json").is_file():
            continue
        if used_model_for_evaluation:
            observed._model = None
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
            model, tokenizer = _load_model(args.checkpoint, "cuda:0")
            if args.parent:
                args.parent.apply(model)
            observed._model = model
        target = exact_budget(rate, total)
        spec["context"] = {**context, "d2_program": Path(d2["program"]).read_text(), "d2_basis": d2["basis"],
                           "target_sparsity": rate, "target_pruned": target, "total_weights": total,
                           "newly_pruned_target": target - (args.parent.pruned if args.parent else 0)}
        spec["target_pruned"] = target
        spec["normalize_p1_proposals"] = args.p1_normalize_proposals
        spec["bounded_priority"] = args.recursive_repair
        if args.p1_normalize_proposals:
            spec["context"]["p1_budget_recovery"] = "relative_proposal_normalization"
        p1_tools = {**tools, "get_sensitivity_profile": sensitivity_profile_tool(d2["scores"], rate, spec["modules"])}

        p1_task = (
            "Choose the cumulative weight removal counts. get_sensitivity_profile can summarize the measured D2 scores. "
            "Submit <allocation>...</allocation> that assigns the integer dict allocation, with a short <basis>. "
            "You can call api.round_counts(proposed_counts) to round your own real-valued cumulative counts. "
            "It only rounds each count up or down to meet target_pruned exactly. Supply counts, not fractions. "
            "You may instead write exact integer counts directly. Keep the analysis focused on the evidence and rule. "
            "Optional uniform reference:\n"
            "remaining = sum(weight_counts[n] - parent_counts[n] for n in modules)\n"
            "new = target_pruned - sum(parent_counts.values())\n"
            "proposed = {n: parent_counts[n] + new * (weight_counts[n] - parent_counts[n]) / remaining for n in modules}\n"
            "allocation = api.round_counts(proposed)\n"
            "Fixed function:\n" + _ALLOCATION_TEMPLATE
        )
        template = _ALLOCATION_TEMPLATE
        if args.recursive_repair:
            template = PRIORITY_TEMPLATE
            p1_task = (
                "Design a pruning priority for each Linear. Higher D2 means greater predicted damage, so all "
                "else equal it favors protection. Higher priority means more willingness to prune per remaining "
                "weight. Assign priority, a dict of positive finite Python numbers keyed by every module. "
                "D2 may return scalar values or curve points with sparsity and score. Use get_sensitivity_profile "
                "to inspect D2 across projection types. Explain how your rule responds to D2 and real observations. "
                "The harness handles exact integer budgets, weighting by live count and bounds of 40%–60% cumulative. "
                "Return priority scores directly. Equal priority: priority = {n: 1.0 for n in modules}. "
                "An example when nonnegative d is comparable is priority = {n: 1 / (1 + d[n]) for n in modules}. "
                "Choose your own rule. Submit only the missing Python statements via submit_program. Fixed function:\n"
                + template
            )

        def parse_p1(reply):
            if args.recursive_repair:
                body, basis = allocation_submission(reply)
                code = template.replace("<ALGORITHM>", indent(body, "    "))
                _compile_program(code, "allocate_sparsity")
                return code, basis
            return parse_algorithm(reply, "allocation", "allocate_sparsity", allocation_submission, template)

        p1 = stage_session(model, tokenizer, "p1", folder / "p1", spec, p1_task,
                           p1_tools, parse_p1, timeout=300, options=options)
        counts = p1["counts"]
        additional_counts = {name: count - spec["modules"][name]["parent_pruned"] for name, count in counts.items()}
        grouping_inputs = {
            "importance_source": context["d1_program"], "modules": spec["modules"], "counts": additional_counts,
        }
        p2_observation = observed.tools(grouping_inputs=grouping_inputs)
        comparison = GroupingProbe(observed, model, args.output / "inspect", grouping_inputs)
        p2_tools = {"compare_grouping": comparison.tool(), **tools, "inspect": p2_observation["inspect"],
                    "get_allocation": module_tool("get_allocation", "Read the exact additional P1 count.", additional_counts)}
        spec["context"] = {key: value for key, value in spec["context"].items() if key not in {"d1_basis", "d2_basis"}}
        spec["context"].update(p1_program=Path(p1["program"]).read_text(), p1_target_pruned=p1["target_pruned"])
        spec["counts"] = counts

        if args.p2_candidates:
            rounds = folder / "p2-candidates"
            p2_options = ({**options, "submission_evidence_tool": "compare_grouping"}
                          if args.recursive_repair else EDITOR_OPTIONS)
            plans = prepare_candidates(model, tokenizer, rounds, spec, p2_tools, run_worker, p2_options)
            observed._model = None
            del comparison, p2_tools, model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
            evaluate_p2_candidates(args, rounds, spec, plans, rate, total)
            return

        def parse_p2(reply):
            return parse_algorithm(reply, "grouping", "construct_groups", grouping_submission, _GROUPING_TEMPLATE)

        stage_session(model, tokenizer, "p2", folder / "p2", spec,
            "Construct comparison groups within exactly one named Linear. The harness invokes this code "
            "separately for each of the 248 modules. The variables rows and cols are the current matrix shape, "
            "and prune_count is the exact integer P1 budget for this one matrix. Return groups and group_budgets "
            "for that matrix alone. A slice is {'slice':[row_start,row_stop,col_start,col_stop]} with half-open "
            "bounds inside [0,rows] and [0,cols]. You can also use {'indices':[flat row-major positions]}. "
            "Every live position must belong to one group. Each group's budget is an integer within its capacity, "
            "and sum(group_budgets) must equal prune_count. The parent is dense: parent_pruned is 0 and "
            "parent_mask is None, which means every weight is eligible. No parent-mask inspection is needed. "
            "Use inspect to analyze the actual D1 score tensor S for modules you choose. Compare representative "
            "depths or module types when proposing a rule that will run on all modules. If groups get different "
            "sparsities, explain what evidence supports that difference and how the code implements it. "
            "Before submitting, call compare_grouping(module=<exact Linear name from list_modules>). "
            "This measures row-wise versus whole-matrix with the same D1 scores and exact P1 count on identical C4 inputs. "
            "It needs only the module name and already calculates both budgets and all error metrics. "
            "Use it directly for trials rather than repeating these calculations in inspect. "
            "Cite at least one evidence ID from this tool and explain how the overall and tail errors change your decision. "
            "You can test up to six distinct modules. If the metrics disagree, probe another depth or projection as needed. "
            "The grouping program can read the same scores via api.importance(module). Example optional bodies:\n"
            "Single group: groups = [{'slice': [0, rows, 0, cols]}]; group_budgets = [prune_count]\n"
            "Equal row groups:\n"
            "groups = [{'slice': [i, i + 1, 0, cols]} for i in range(rows)]\n"
            "q, r = divmod(prune_count, rows)\n"
            "group_budgets = [q + int(i < r) for i in range(rows)]\n"
            "api.round_counts is for the P1 multi-module budget. Submit the P2 code and a short evidence basis. "
            "Fixed function:\n" + _GROUPING_TEMPLATE,
            p2_tools, parse_p2, timeout=500)
        p3_path = folder / "p2" / "masks.json"
        if p3_path.is_file():
            mask = read_json(p3_path)
        else:
            print("P3 masks", rate, flush=True)
            mask = run_worker("p3", spec, folder / "p2", 3600)
        print("V for RSI", rate, flush=True)
        apply_masks(model, mask)
        pruning = {"target_pruned": exact_budget(rate, total), "actual_pruned": mask["pruned"],
                   "actual_sparsity": mask["pruned"] / total, "mask_report": str(folder / "p2" / "masks.json")}
        evaluate(model, tokenizer, args, folder, method="rsi", rate=rate, total=total, pruning=pruning)
        used_model_for_evaluation = True


def baseline(args):
    from .baselines import prune_baseline

    report, rows = _observations(args.observed)
    ids = torch.load(args.observed / "calibration_input_ids.pt", map_location="cpu", weights_only=True)
    total = sum(math.prod(row["weight_shape"]) for row in rows.values())
    for rate in args.rates:
        folder = args.output / f"s{int(rate * 100):02d}"
        folder.mkdir(exist_ok=True)
        if (folder / "evaluation.json").is_file():
            continue
        model, tokenizer = _load_model(args.checkpoint, "cuda:0")
        if args.parent:
            args.parent.apply(model)
        modules = {name: model.get_submodule(name) for name in rows}
        if not all(isinstance(module, nn.Linear) for module in modules.values()):
            raise ValueError("Baseline target set must be the observed Linear modules.")
        with (folder / "pruning.jsonl").open("w", encoding="utf-8", buffering=1) as logger:
            def log(event):
                logger.write(json.dumps(event, allow_nan=False) + "\n")
            result = prune_baseline(model, ids, modules, rate, args.method, project=Path.cwd(), log=log, parent=args.parent)
        write_json(folder / "pruning.json", result)
        evaluate(model, tokenizer, args, folder, method=args.method, rate=rate, total=total, pruning=result)
        del modules, model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def fixed_reference(args):
    _, rows = _observations(args.observed)
    model, tokenizer = _load_model(args.checkpoint, "cuda:0")
    args.parent.apply(model)
    observed = ObservationTools(model, args.observed, args.output / "inspect")
    spec = observed_spec(args, observed)
    rate = args.rates[0]
    modules = spec["modules"]
    sizes = [info["weight_count"] for info in modules.values()]
    total = sum(sizes)
    target = exact_budget(rate, total)
    counts = dict(zip(modules, _proportional_counts(sizes, target), strict=True))
    _validate_counts(counts, modules, target)
    folder = args.output / "s50"
    case = folder / args.method
    case.mkdir(parents=True, exist_ok=True)
    if (case / "evaluation.json").is_file():
        return
    path = case / "importance.py"
    code = (args.fixed_importance.read_text(encoding="utf-8") if args.fixed_importance
            else _make_program(WANDA_EXPRESSION)[1])
    path.write_text(code, encoding="utf-8")
    spec.update(importance=str(path), counts=counts, target_pruned=target, variants=[args.method])
    write_json(case / "allocation.json", {"counts": counts, "target_pruned": target, "rule": "uniform_cumulative"})
    run_worker("candidate_plan", spec, case, 500)
    masks = run_worker("candidate_masks", spec, folder, 3600)[args.method]
    apply_masks(model, masks)
    pruning = {"target_pruned": target, "actual_pruned": masks["pruned"], "mask_sha256": masks["mask_sha256"],
               "mask_report": str(case / "masks.json"), "d1_program_sha256": sha256(path),
               "grouping": "row_wise", "allocation": "uniform_cumulative", "calibration_state": "frozen_parent"}
    evaluate(model, tokenizer, args, case, method=args.method, rate=rate, total=total, pruning=pruning)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("rsi", "wanda", "sparsegpt", "reference", "old_d1"), required=True)
    parser.add_argument("--observed", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rates", type=float, nargs="+", default=(0.5, 0.6))
    parser.add_argument("--ppl-tokens", type=int, default=32768)
    parser.add_argument("--questions-per-task", type=int, default=256)
    parser.add_argument("--diagnose-only", action="store_true", help="Finish shared D1 and D2 before separate rate runs.")
    parser.add_argument("--p2-candidates", action="store_true", help="Run one Thinking P2 session for C1 and C2 plus row-wise C0 at one target rate.")
    parser.add_argument("--p1-normalize-proposals", action="store_true")
    parser.add_argument("--recursive-repair", action="store_true")
    parser.add_argument("--fixed-importance", type=Path)
    args = parser.parse_args()
    if any(not 0 < rate < 1 for rate in args.rates):
        parser.error("All target rates must fall strictly between zero and one.")
    if args.diagnose_only and args.method != "rsi":
        parser.error("Diagnosis is available for the RSI method.")
    if args.p2_candidates and (args.method != "rsi" or args.diagnose_only or len(args.rates) != 1):
        parser.error("--p2-candidates requires --method rsi, one target rate and a complete run.")
    args.observed = args.observed.resolve(strict=True)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    report = read_json(args.observed / "observe_report.json")
    args.checkpoint = Path(report["checkpoint"]).resolve(strict=True)
    manifest = report.get("parent_mask_manifest")
    args.parent = PackedParent(manifest, verify=True) if manifest else None
    if args.parent:
        if args.parent.digest != report["parent_mask_sha256"] or args.parent.pruned != report["parent_pruned"]:
            parser.error("Observed parent metadata differs from the saved mask.")
        if args.method == "rsi" and not (args.p2_candidates or (args.diagnose_only and args.recursive_repair)):
            parser.error("Recursive RSI requires a P2 candidate run or an audited D1/D2-only run.")
        total = sum(math.prod(item["shape"]) for item in args.parent.modules.values())
        if any(exact_budget(rate, total) <= args.parent.pruned for rate in args.rates):
            parser.error("A recursive target must prune more weights than the parent.")
    if args.recursive_repair and not (
        args.parent and args.method == "rsi" and (args.p2_candidates or args.diagnose_only) and args.rates == [0.5]
        and not args.p1_normalize_proposals
    ):
        parser.error("The repaired RSI mode requires an observed parent and a 50% target.")
    if args.method in {"reference", "old_d1"}:
        if not args.parent or args.rates != [0.5] or bool(args.fixed_importance) != (args.method == "old_d1"):
            parser.error("Fixed comparisons require a 50% run from the observed parent, with a program for old_d1.")
        fixed_reference(args)
    elif args.method == "rsi":
        live_rsi(args)
    else:
        baseline(args)


if __name__ == "__main__":
    main()
