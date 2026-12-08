"""Build one reference and two independently validated plans from one P2 session."""

from __future__ import annotations

import json
import re

from diagnosis.editor_session import run_editor_session
from diagnosis.importance import _unfence
from diagnosis.validator import _compile_program

from .live_programs import read_json, write_json


_TASK = """Design two policies for grouping weights before mask-only pruning. Both programs
are called separately for each observed Linear. Keep D1 importance and the exact P1 budget.

C1 is conservative. Use None to keep the fixed per-output-row reference on any module.
Change grouping only on modules supported by the evidence, within 20% of all targeted weights.
C2 is exploratory. It may use any legal grouping on any module, or None for the reference.
Your final programs only return groups. The harness distributes the P1 removal count by
live group capacity with deterministic integer rounding. Groups cover all live weights exactly once.
A compact group is {'slice': [row_start, row_stop, col_start, col_stop]}, using half-open bounds.
For small noncontiguous groups you may use {'indices': [flat row-major positions]} (2M explicit
positions per candidate at most; use slices for large matrices). Slices automatically exclude old zeros.
prune_count is the number of additional removals, beyond the irrevocable parent mask.

Run compare_grouping with the exact module name to measure both row-wise and whole-matrix at
the same budget. Read its per-metric lower_value labels, including overall error and channel
P99. Only this fixed pair is probed; a custom policy is evaluated later. Choose modules and
explain where the observed tradeoffs support your two programs. At least one basis must cite
an actual p2-obs evidence ID from compare_grouping. Return both candidates in a single call
to submit_program. Different code can make the same mask; submit what the evidence supports.

Each code argument is a complete Python function with this signature:
def construct_groups(api, module, prune_count):
    info = api.structure(module)
    rows, cols = info['weight_shape']
    return None

Return None for fixed row-wise grouping, or return a list such as
[{'slice': [0, rows, 0, cols]}] for whole-matrix grouping. Do not return budgets.
Grouping code can read api.importance(module). Use substring membership such as
'mlp' in module to match a module class, or info['block_index'] to match a depth.
"""


def prepare_candidates(model, tokenizer, folder, spec, tools, run_worker, editor_options):
    folder.mkdir(parents=True, exist_ok=True)
    for key in ("c0", "c1", "c2"):
        (folder / key).mkdir(exist_ok=True)
    total = sum(info["weight_count"] for info in spec["modules"].values())
    cap = total // 5
    report_path = folder / "report.json"
    if report_path.is_file():
        return read_json(report_path)
    resume_path = folder / "resume_observations.json"
    resumed = read_json(resume_path) if resume_path.is_file() else None
    evidence = resumed["evidence"] if resumed else []
    accepted = {}

    def submit(c1_code, c1_basis, c2_code, c2_basis):
        claims = (c1_basis, c2_basis)
        cited = set(re.findall(r"\bp2-obs:\d+\b", "\n".join(claims)))
        probes = {event["evidence_id"] for event in evidence if event["tool"] == "compare_grouping"}
        if not cited & probes:
            raise ValueError("Use compare_grouping before submitting; cite at least one of its exact evidence IDs.")
        submissions = {"c1": (c1_code, c1_basis, cap), "c2": (c2_code, c2_basis, None)}
        for key, (raw, basis, limit) in submissions.items():
            if not basis.strip():
                raise ValueError(f"{key.upper()}: provide the reasoning that supports your rule.")
            code = _unfence(raw).strip() + "\n"
            if accepted.get(key, {}).get("code") == code:
                accepted[key]["basis"] = basis
                continue
            try:
                _compile_program(code, "construct_groups")
                case = folder / key
                program = case / "construct_groups.py"
                program.write_text(code, encoding="utf-8")
                plan = run_worker("candidate_plan", {**spec, "program": str(program), "change_cap": limit}, case, 500)
            except (SyntaxError, ValueError) as error:
                accepted.pop(key, None)
                raise ValueError(f"{key.upper()}: {error}") from error
            accepted[key] = {**plan, "program": str(program), "code": code, "basis": basis}
        return {"candidates": accepted, "evidence": evidence, "cited_trial_ids": sorted(cited & probes)}

    fields = {f"{key}_{field}": {
        "type": "string", "description": "Complete construct_groups function." if field == "code"
        else "Design rationale and relevant evidence IDs."
    } for key in ("c1", "c2") for field in ("code", "basis")}
    schema = {"type": "function", "function": {"name": "submit_program",
        "description": "Submit C1 and C2 together after using compare_grouping.",
        "parameters": {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}}}
    tools = {**tools, "submit_program": (schema, submit)}
    context = {**spec["context"], "c1_weight_cap": cap, "total_target_weights": total}
    options = {**editor_options, "enable_thinking": True}
    task = _TASK
    if spec["context"].get("p1_budget_recovery"):
        options["handoff_on_thinking_limit"] = True
    if resumed:
        context["saved_observations"] = evidence
        task += ("\nYou already completed the Thinking exploration in an earlier process. "
                 "Its actual observations and IDs are supplied in saved_observations. Use these results as the "
                 "prior tool responses and submit C1 and C2 now. Only the submission tool is available.")
        options.update(enable_thinking=False, max_tool_calls=0)

    def require_native_submission(_):
        raise ValueError("Call submit_program with c1_code, c1_basis, c2_code and c2_basis.")

    result = run_editor_session(model, tokenizer,
        [{"role": "system", "content": task}, {"role": "user", "content": json.dumps(context, ensure_ascii=False)}],
        tools, require_native_submission, folder, evidence=evidence, evidence_prefix="p2-obs",
        submission_tool="submit_program", **options)
    reference = run_worker("candidate_plan", {**spec, "program": None}, folder / "c0", 500)
    result["candidates"]["c0"] = {**reference, "basis": "Fixed row-wise reference."}
    result["generation_settings"] = {**options, "do_sample": False}
    if resumed:
        result["resumed_from"] = resumed["source_log"]
        result["exploration_enable_thinking"] = True
    write_json(report_path, result)
    return result
