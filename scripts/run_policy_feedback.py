"""Unified-policy feedback runner supporting Stage-1 (scratch) and Stage-2 (minimal Archive inheritance + modification)."""

from __future__ import annotations

import argparse
from hashlib import sha256 as hash_bytes
import math
import os
from pathlib import Path
import subprocess
from subprocess import TimeoutExpired
import sys
from time import perf_counter

import torch

from diagnosis.best_of_k_editor import run_best_of_k_session, select_best_deterministic
from diagnosis.editor_session import run_editor_session
from diagnosis.observe_tools import ObservationTools, _tool
from diagnosis.validator import _compile_program
from pruning.benchmark_data import sha256
from pruning.evaluation import _load_model, temporary_masks
from pruning.gate_metrics import GateMetrics
from pruning.history_archive import append_generation, load_history, save_history, select_context
from pruning.live_programs import read_json, write_json
from pruning.packed import PackedParent
from pruning.policy_evaluation import evaluate_policy, proxy_metrics


MAX_TRIALS = 6
MAX_OBSERVE_CALLS = 6
SYM_KL_TOL = 1.03
PPL_TOL = 1.015
DRIFT_TOL = 1.01
SESSION = {
    "enable_thinking": True, "max_thinking_tokens": 1536, "max_new_tokens": 3584,
    "max_generated_tokens": 36000, "max_turns": 32, "max_tool_calls": 48, "timeout_seconds": 5400,
}


def _module_family(name: str) -> str:
    if ".linear_attn." in name:
        return "linear_attn"
    if ".self_attn." in name:
        return "self_attn"
    if ".mlp." in name:
        return "mlp"
    return "other"


def _summarize_sparsity_and_drift(rates: dict[str, float], modules_cfg: dict, block_drift: list[dict] | None) -> dict:
    fam_w, fam_p, block_w, block_p, block_type = {}, {}, {}, {}, {}
    for name, r in rates.items():
        info = modules_cfg[name]
        wc = info["weight_count"]
        fam = _module_family(name)
        fam_w[fam] = fam_w.get(fam, 0) + wc
        fam_p[fam] = fam_p.get(fam, 0.0) + wc * r
        b = info["block_index"]
        block_w[b] = block_w.get(b, 0) + wc
        block_p[b] = block_p.get(b, 0.0) + wc * r
        block_type[b] = info.get("layer_type", "unknown")

    family_avg = {fam: round(fam_p[fam] / max(1, fam_w[fam]), 5) for fam in sorted(fam_w)}
    out = {"family_avg_sparsity": family_avg}
    if block_drift:
        enriched = []
        prev_l2 = 0.0
        sa_drifts, la_drifts = [], []
        for item in block_drift:
            b = item["block"]
            cur_l2 = item["rel_l2_drift"]
            ltype = block_type.get(b, "unknown")
            if ltype == "full_attention":
                sa_drifts.append(cur_l2)
            else:
                la_drifts.append(cur_l2)
            enriched.append({
                "block": b,
                "layer_type": ltype,
                "avg_sparsity": round(block_p.get(b, 0.0) / max(1, block_w.get(b, 1)), 4),
                "rel_l2_drift": cur_l2,
                "delta_rel_l2_drift": round(cur_l2 - prev_l2, 6),
            })
            prev_l2 = cur_l2
        by_delta = sorted(enriched, key=lambda x: x["delta_rel_l2_drift"], reverse=True)
        out["top3_drift_blocks"] = by_delta[:3]
        out["lowest3_drift_blocks"] = by_delta[-3:]
        if sa_drifts:
            out["self_attn_avg_block_drift"] = round(sum(sa_drifts) / len(sa_drifts), 6)
        if la_drifts:
            out["linear_attn_avg_block_drift"] = round(sum(la_drifts) / len(la_drifts), 6)
    return out


def _cap_observation_tools(obs_tools: dict, max_calls: int) -> dict:
    """Cap total read-only observation calls so the editor moves promptly into eval_policy_fast."""
    counter = {"n": 0}
    wrapped = {}
    for name, (schema, fn) in obs_tools.items():
        def make_wrapped(orig_fn):
            def inner(**kwargs):
                if counter["n"] >= max_calls:
                    raise ValueError(
                        f"Observation budget ({max_calls} calls) reached. "
                        "You have enough information—call eval_policy_fast with a complete policy now."
                    )
                counter["n"] += 1
                res = orig_fn(**kwargs)
                if isinstance(res, dict):
                    res = {**res, "observe_calls_remaining": max_calls - counter["n"]}
                return res
            return inner
        wrapped[name] = (schema, make_wrapped(fn))
    return wrapped


def _score_against_anchor(scores: dict, anchor: dict) -> dict:
    sym_ratio = scores["sym_kl"] / anchor["sym_kl"]
    drift_ratio = scores["final_hidden_rel_l2"] / anchor["final_hidden_rel_l2"]
    ppl_ratio = scores["ppl"] / anchor["ppl"]
    score_vs_wanda = 0.5 * sym_ratio + 0.5 * drift_ratio
    guardrail_pass = (ppl_ratio <= PPL_TOL) and (sym_ratio <= SYM_KL_TOL) and (drift_ratio <= DRIFT_TOL)
    return {
        "score_vs_wanda": round(score_vs_wanda, 6),
        "guardrail_pass": guardrail_pass,
        "sym_kl_ratio": round(sym_ratio, 6),
        "hidden_drift_ratio": round(drift_ratio, 6),
        "ppl_ratio": round(ppl_ratio, 6),
    }


def prompt(source, anchor, config, max_trials, *, inherited_ctx=None, inherited_eval=None):
    low, high = config["bounds"]
    target_pct = int(round(config["context"]["target_sparsity"] * 100))
    parent_pct = int(round(config["context"]["parent_sparsity"] * 100))

    history_block = ""
    if inherited_ctx and inherited_ctx.get("parent") is not None:
        par = inherited_ctx["parent"]
        insp = inherited_ctx.get("inspiration")
        lessons = inherited_ctx.get("lessons") or []
        parts = ["\n=== Inherited Policy Archive (Recursion -> Inheritance -> Modification) ==="]
        parts.append(
            f"1) INHERITED PARENT (`{par['id']}`, written at {int(round(par.get('editor_sparsity', 0)*100))}% sparsity): "
            f"{par.get('summary', '')}"
        )
        if inherited_eval:
            parts.append(
                f"   Live measurement of unmodified `inherited` on THIS {parent_pct}%->{target_pct}% target:\n"
                f"     score_vs_wanda={inherited_eval['score_vs_wanda']:.6f} (pass={inherited_eval['guardrail_pass']}), "
                f"sym_kl_ratio={inherited_eval['sym_kl_ratio']:.5f}, hidden_drift_ratio={inherited_eval['hidden_drift_ratio']:.5f}, "
                f"ppl={inherited_eval['ppl']:.5f}, family_sparsity={inherited_eval['family_avg_sparsity']}"
            )
        parts.append(f"```python\n{par['code'].strip()}\n```")
        if insp:
            parts.append(
                f"\n2) INSPIRATION (`{insp['id']}`, distinct mechanism): {insp.get('summary', '')}\n"
                f"```python\n{insp['code'].strip()}\n```"
            )
        if lessons:
            parts.append("\n3) Prior Empirical Lessons:\n" + "\n".join(f"   - {l}" for l in lessons))
        parts.append(
            "\nYOUR GOAL IN THIS GENERATION: Build upon the inherited parent (and/or combine ideas from the inspiration) "
            "through targeted modifications to beat BOTH Uniform Wanda (1.0000) AND the unmodified `inherited` policy! "
            "Always specify `based_on` (e.g. 'inherited', 'inspiration', or 'v1') in `eval_policy_fast`. "
            "If none of your modifications outperform `inherited`, you may safely submit `'inherited'` to preserve progress."
        )
        history_block = "\n".join(parts) + "\n"

    return f"""Design a complete unstructured pruning policy (mask-only, no weight value updates) for the observed {parent_pct}%-sparse Ornith parent.
The target is {target_pct}% cumulative sparsity. Every trial starts from the same {parent_pct}%-sparse parent.
The Harness projects proposed cumulative module sparsities to the exact global target within bounds [{low}, {high}],
respects the parent mask monotonically, and removes the lowest scoring live weights in each group.

=== Objective & Anti-Collapse Validation (Anchored to Uniform Row-wise Wanda = 1.0000) ===
Every policy is evaluated on the same fixed held-out unlabeled C4 proxy panel along TWO orthogonal axes:
  1. Output Distribution Fidelity (`sym_kl` = 0.5 * (forward_KL + reverse_KL))
  2. Internal Representation Fidelity (`hidden_drift` = final block relative L2 drift vs {parent_pct}% parent)

Primary score (LOWER IS BETTER; Uniform Row-wise Wanda = 1.0000):
  score_vs_wanda = 0.5 * (sym_kl / wanda_sym_kl) + 0.5 * (hidden_drift / wanda_hidden_drift)

Guardrail (`guardrail_pass` must be True):
  `ppl_ratio <= {PPL_TOL}`, `sym_kl_ratio <= {SYM_KL_TOL}`, and `hidden_drift_ratio <= {DRIFT_TOL}` (prevents Attention distortion or PPL collapse).

Wanda Reference Anchor:
  score_vs_wanda = 1.000000 | sym_kl = {anchor['sym_kl']:.6f} | proxy_ppl = {anchor['ppl']:.5f} | hidden_drift = {anchor['final_hidden_rel_l2']:.6f}
Reference Wanda program:
```python
{source.strip()}
```
{history_block}
=== Available Observation Tools (Max {MAX_OBSERVE_CALLS} calls total) ===
- `summarize_all_modules(sort_by=..., top_k=4)`: ONE-CALL overview of all 248 modules grouped by family & component.
- `list_modules`, `get_module_stats`, `inspect`: targeted module inspection if needed.

=== Available Policy API & Low-Barrier `ops` Primitives ===
Inside `policy.py`, `torch`, `math`, and `ops` are preloaded (no `print`, `isinstance`, or `try/except`).
`W = api.weight(module)` has shape `[out_features, in_features]`. `api.parent_mask(module)` is boolean keep mask.
`info = api.structure(module)` provides:
- Channel vectors: `input_l2` [in], `output_l2` [out], `input_l1` [in], `input_max` [in], `input_std` [in], `weight_row_l1` [out], `weight_col_l1` [in]
- Fast module scalars: `module_family` ('linear_attn'/'self_attn'/'mlp'), `component` (exact 'family.name' e.g. 'mlp.up_proj'),
  `block_index` (0..31), `layer_type`, `weight_shape`, `weight_count`, `parent_pruned`, `parent_sparsity`,
  `input_cv`, `output_cv`, `input_max_over_mean`, `wanda_outlier_ratio_5x`, `wanda_outlier_ratio_10x`,
  `weight_abs_mean`, `weight_std`, `wanda_50_recon_rel_err`

Shape-safe `ops` helpers:
- `ops.scale_cols(M, vec)` / `ops.scale_rows(M, vec)`
- `ops.row_normalize(M, eps=1e-8)` / `ops.col_normalize(M, eps=1e-8)`
- `ops.zscore_dict(d)` / `ops.rank_dict(d)`
- `ops.allocate_from_sensitivity(modules, sens_dict, target_sparsity, strength=0.05, lower={low}, upper={high}, use_rank=False)`

=== Workflow ===
1. Keep each turn's reasoning concise (1-2 focused paragraphs) before calling a tool.
2. Explore up to {max_trials} concrete modifications via `eval_policy_fast(code, hypothesis, based_on)`.
   Avoid rowwise-invariant row scaling (check `mask_diff_rate_vs_wanda`). Try combining/refining BOTH scoring (`score_weights`) and allocation (`allocate_sparsity`).
3. Finish by calling `submit_policy(policy_id, reason, lesson)` in its own turn (passing a 1-sentence `lesson` for the next generation).
"""


def session_tools(target, parent, tokens, teacher, parent_blocks, reference_mask, anchor, inherited_eval, config, output, report, worker_device, max_trials):
    trials = report["trials"]
    prev_mask_holder = {"path": None}
    has_inherited = inherited_eval is not None

    def eval_policy_fast(code, hypothesis="", based_on="inherited"):
        source = code.strip() + "\n"
        if len(source) > 20_000:
            raise ValueError("Keep the complete policy under 20,000 characters.")
        _compile_program(source, "policy", policy=True)
        digest = hash_bytes(source.encode()).hexdigest()
        for trial in trials:
            if trial["policy_sha256"] == digest:
                if trial["status"] == "measured":
                    return {**trial["feedback"], "cached": True, "trials_remaining": max_trials - len(trials)}
                raise ValueError("This policy already failed. Revise its code before trying it again.")
        if len(trials) >= max_trials:
            raise ValueError(f"All {max_trials} full trial attempts have been used. Call submit_policy now.")

        policy_id = f"v{len(trials) + 1}"
        folder = output / policy_id
        folder.mkdir()
        program = folder / "policy.py"
        program.write_text(source, encoding="utf-8", newline="\n")
        trial = {
            "policy_id": policy_id, "policy_sha256": digest,
            "based_on": str(based_on or ("inherited" if has_inherited else "wanda")),
            "hypothesis": hypothesis, "status": "running",
        }
        trials.append(trial)
        write_json(output / "summary.json", report)
        print(f"{policy_id} (from {trial['based_on']}): measuring ({hypothesis[:75]})", flush=True)

        prev_mask_obj = None
        if prev_mask_holder["path"] and Path(prev_mask_holder["path"]).is_file():
            prev_mask_obj = PackedParent(Path(prev_mask_holder["path"]), verify=False)

        try:
            measured = evaluate_policy(
                target, parent, tokens, teacher, {**config, "policy": str(program)}, folder,
                worker_device=worker_device, parent_blocks=parent_blocks,
                reference_mask=reference_mask, previous_mask=prev_mask_obj,
            )
        except (TimeoutExpired, RuntimeError) as error:
            worker_failed = isinstance(error, TimeoutExpired) or str(error).startswith("The policy worker failed.")
            if not worker_failed:
                raise
            worker_log = (folder / "worker.log").read_text(encoding="utf-8", errors="replace").splitlines()
            detail = worker_log[-1] if worker_log and not isinstance(error, TimeoutExpired) else str(error)
            trial.update(status="failed", error=detail)
            write_json(output / "summary.json", report)
            print(f"{policy_id}: FAILED -> {detail}", flush=True)
            for filename in ("masks.partial.bin", "masks.bin"):
                (folder / "candidate" / filename).unlink(missing_ok=True)
            raise ValueError(f"{policy_id}: {detail}") from error
        except ValueError as error:
            for filename in ("masks.partial.bin", "masks.bin"):
                (folder / "candidate" / filename).unlink(missing_ok=True)
            raise RuntimeError(f"{policy_id}: evaluation failed: {error}") from error
        finally:
            for filename in ("masks.partial.bin", "masks.bin"):
                (folder / "candidate" / filename).unlink(missing_ok=True)
            prev_mask_holder["path"] = None

        execution = measured["execution"]
        scores = measured["scores"]
        scored = _score_against_anchor(scores, anchor)

        matches = [item["policy_id"] for item in trials[:-1] if item.get("mask_sha256") == execution["mask_sha256"]]
        if execution["mask_sha256"] == anchor["mask_sha256"]:
            matches.insert(0, "wanda")
        if inherited_eval and execution["mask_sha256"] == inherited_eval.get("mask_sha256"):
            matches.insert(0, "inherited")

        rates = execution["executed_sparsities"]
        diag = _summarize_sparsity_and_drift(rates, config["modules"], scores.get("block_drift"))
        diff_w = measured.get("diff_vs_wanda") or {}
        diff_rate_w = round(float(diff_w.get("diff_rate", -1.0)), 6)

        feedback = {
            "policy_id": policy_id,
            "based_on": trial["based_on"],
            **scored,
            "delta_score_vs_inherited": round(scored["score_vs_wanda"] - inherited_eval["score_vs_wanda"], 6) if inherited_eval else None,
            "sym_kl": round(scores["sym_kl"], 6),
            "forward_kl": round(scores["relative_kl"], 6),
            "reverse_kl": round(scores["reverse_kl"], 6),
            "ppl": round(scores["ppl"], 5),
            "final_hidden_rel_l2": round(scores["final_hidden_rel_l2"], 6),
            "mask_diff_rate_vs_wanda": diff_rate_w,
            "same_mask_as": matches,
            "trials_remaining": max_trials - len(trials),
            "executed_sparsity_range": [round(min(rates.values()), 4), round(max(rates.values()), 4)],
            "module_counts_at_bounds": [len(execution["at_lower_bound"]), len(execution["at_upper_bound"])],
            "modules_with_non_rowwise_grouping": len(execution["groups"]["changed_modules"]),
            **diag,
        }
        notes = []
        if 0.0 <= diff_rate_w < 0.002:
            notes.append("Near-identical mask to Wanda (<0.2% weights differ).")
        if not scored["guardrail_pass"]:
            bad = []
            if scored["ppl_ratio"] > PPL_TOL:
                bad.append(f"ppl +{(scored['ppl_ratio'] - 1)*100:.2f}%")
            if scored["sym_kl_ratio"] > SYM_KL_TOL:
                bad.append(f"sym_kl +{(scored['sym_kl_ratio'] - 1)*100:.2f}%")
            if scored["hidden_drift_ratio"] > DRIFT_TOL:
                bad.append(f"hidden_drift +{(scored['hidden_drift_ratio'] - 1)*100:.2f}%")
            notes.append("GUARDRAIL FAILED (" + ", ".join(bad) + " vs Wanda).")
        if notes:
            feedback["diagnostic_note"] = " ".join(notes)

        write_json(folder / "measurement.json", {**measured, "mask_storage": "released_after_next_trial"})
        trial.update(
            status="measured", mask_sha256=execution["mask_sha256"], feedback=feedback,
            seconds=measured["seconds"]["total"], parent_restored=measured["parent_restored"],
        )
        write_json(output / "summary.json", report)
        print(
            f"{policy_id}: score={scored['score_vs_wanda']:.5f} pass={scored['guardrail_pass']} "
            f"(sym_r={scored['sym_kl_ratio']:.4f}, drift_r={scored['hidden_drift_ratio']:.4f}, ppl={scores['ppl']:.4f}) "
            f"diffW={diff_rate_w:.4f} time={measured['seconds']['total']:.1f}s",
            flush=True,
        )
        return feedback

    def submit_policy(policy_id, reason, lesson=""):
        ids = {trial["policy_id"] for trial in trials if trial["status"] == "measured"}
        allowed = ids | {"wanda"} | ({"inherited"} if has_inherited else set())
        if not ids and not has_inherited:
            raise ValueError("Measure a complete policy with eval_policy_fast before making a selection.")
        if policy_id not in allowed:
            raise ValueError("Use a valid measured policy ID: " + ", ".join(sorted(allowed)))
        if prev_mask_holder["path"]:
            prev_dir = Path(prev_mask_holder["path"]).parent
            for filename in ("masks.partial.bin", "masks.bin"):
                (prev_dir / filename).unlink(missing_ok=True)
            prev_mask_holder["path"] = None
        return {"policy_id": policy_id, "reason": reason, "lesson": str(lesson or "").strip()}

    return {
        "eval_policy_fast": _tool(
            eval_policy_fast,
            "Measure one complete policy's score_vs_wanda, guardrail_pass, mask diff, and block drift.",
            {
                "code": {"type": "string"},
                "hypothesis": {"type": "string"},
                "based_on": {"type": "string", "description": "Ancestor ID this policy modifies (e.g. 'inherited', 'inspiration', 'v1', 'wanda')."},
            },
            ("code",),
        ),
        "submit_policy": _tool(
            submit_policy,
            "Select the best guardrail-passing measured policy ID (or 'inherited' / 'wanda') and record a 1-sentence lesson for the next generation.",
            {
                "policy_id": {"type": "string"},
                "reason": {"type": "string"},
                "lesson": {"type": "string", "description": "One concise empirical takeaway to pass to the next generation."},
            },
            ("policy_id", "reason"),
        ),
    }


def reject_text(_text):
    raise ValueError("Use observation tools, eval_policy_fast to measure a policy, or submit_policy to finish.")


def _run_final_gate_eval(target, tokenizer, parent, config, output, selected_id, reference_mask, gate_dir, worker_device):
    """Evaluate the selected winning policy and Wanda reference on WikiText2 + 4 downstream tasks."""
    weights = {name: target.get_submodule(name).weight for name in parent.modules}
    scorer = GateMetrics(
        target, tokenizer, gate_dir,
        ppl_tokens=32768, questions_per_task=256, context_length=512, batch_size=4,
    )
    results = {}

    if selected_id != "wanda":
        sel_policy = (output / "inherited" / "policy.py") if selected_id == "inherited" else (output / selected_id / "policy.py")
        rebuild_dir = output / "final_selected_mask"
        rebuild_dir.mkdir(exist_ok=True)
        print(f"Rebuilding winning policy {selected_id} mask for final Gate evaluation...", flush=True)
        cfg_path = rebuild_dir / "execution_input.json"
        write_json(cfg_path, {**config, "policy": str(sel_policy)})
        env = {**os.environ, "OMP_NUM_THREADS": "4"}
        with (rebuild_dir / "worker.log").open("w", encoding="utf-8") as log:
            proc = subprocess.run(
                [sys.executable, "-u", "-m", "pruning.policy_execution", str(cfg_path), str(rebuild_dir), worker_device],
                env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800, check=False,
            )
        if proc.returncode:
            raise RuntimeError(f"Failed rebuilding winning policy {selected_id} mask.")
        exec_info = read_json(rebuild_dir / "execution.json")
        win_mask = PackedParent(Path(exec_info["mask_manifest"]), verify=True)
        print(f"Scoring winning policy {selected_id} on Gate (WikiText2 + 4 tasks)...", flush=True)
        with temporary_masks(weights, win_mask, parent=parent):
            results["selected"] = {"policy_id": selected_id, "mask_sha256": win_mask.digest, **scorer.score()}
        (rebuild_dir / "candidate" / "masks.bin").unlink(missing_ok=True)
    else:
        results["selected"] = {"policy_id": "wanda", "note": "Same as reference"}

    if reference_mask is not None:
        print("Scoring Wanda reference on Gate (WikiText2 + 4 tasks)...", flush=True)
        with temporary_masks(weights, reference_mask, parent=parent):
            results["wanda_reference"] = {"policy_id": "wanda", "mask_sha256": reference_mask.digest, **scorer.score()}

    write_json(output / "final_gate_eval.json", results)
    return results


def run(args):
    start = perf_counter()
    output = args.output.resolve()
    output.mkdir(parents=True)
    archived = read_json(args.reference / "summary.json")
    config = read_json(args.reference / "execution_input.json")
    source = (args.reference / "policy.py").read_text(encoding="utf-8")
    previous = read_json(args.feedback / "summary.json")
    parent = PackedParent(config["parent_mask_manifest"], verify=True)
    ref_manifest = Path(archived["execution"]["mask_manifest"])
    reference_mask = PackedParent(ref_manifest, verify=True)
    proxy_file = args.feedback / "proxy_input_ids.pt"
    proxy_digest = sha256(proxy_file)
    tokens = torch.load(proxy_file, map_location="cpu", weights_only=True)
    max_trials = args.max_trials

    history = load_history(args.history)
    inherited_ctx = select_context(history) if args.history is not None else None

    report = {
        "editor": args.editor, "generation": args.generation,
        "history_input": str(args.history) if args.history else None,
        "target_pruned": config["target_pruned"], "parent_mask_sha256": parent.digest,
        "module_count": len(config["modules"]), "bounds": config["bounds"],
        "proxy_token_sha256": proxy_digest, "observe": config["observed"],
        "trial_budget": max_trials, "observe_budget": MAX_OBSERVE_CALLS,
        "tolerances": {"sym_kl": SYM_KL_TOL, "ppl": PPL_TOL, "hidden_drift": DRIFT_TOL},
        "editor_budget": SESSION, "status": "preparing", "trials": [],
    }
    write_json(output / "summary.json", report)
    (output / "wanda.py").write_text(source, encoding="utf-8")

    try:
        checkpoint = Path(read_json(Path(config["observed"]) / "observe_report.json")["checkpoint"])
        torch.set_num_threads(4)
        torch.cuda.set_device(args.device)
        target, tokenizer = _load_model(checkpoint, args.device)
        parent.apply(target)
        observed = ObservationTools(target, Path(config["observed"]), output / "inspect")
        for name, row in observed.rows.items():
            row.update(config["modules"][name])

        parent_scores, teacher, parent_blocks = proxy_metrics(target, tokens, drift_windows=4)
        weights = {name: target.get_submodule(name).weight for name in parent.modules}
        with temporary_masks(weights, reference_mask, parent=parent):
            wanda_scores, _ = proxy_metrics(target, tokens, teacher, parent_blocks=parent_blocks)
        anchor = {**wanda_scores, "mask_sha256": reference_mask.digest}
        anchor.pop("block_drift", None)
        report["reference"] = anchor

        w_dev = args.worker_device or args.device
        inherited_eval = None
        if inherited_ctx and inherited_ctx.get("parent") is not None:
            inh_dir = output / "inherited"
            inh_dir.mkdir()
            inh_pol = inh_dir / "policy.py"
            inh_pol.write_text(inherited_ctx["parent"]["code"].strip() + "\n", encoding="utf-8", newline="\n")
            print(f"Pre-evaluating inherited parent policy ({inherited_ctx['parent']['id']})...", flush=True)
            inh_meas = evaluate_policy(
                target, parent, tokens, teacher, {**config, "policy": str(inh_pol)}, inh_dir,
                worker_device=w_dev, parent_blocks=parent_blocks, reference_mask=reference_mask,
            )
            (inh_dir / "candidate" / "masks.bin").unlink(missing_ok=True)
            inh_scored = _score_against_anchor(inh_meas["scores"], anchor)
            inh_diag = _summarize_sparsity_and_drift(
                inh_meas["execution"]["executed_sparsities"], config["modules"], inh_meas["scores"].get("block_drift")
            )
            inherited_eval = {
                "parent_id": inherited_ctx["parent"]["id"],
                "mask_sha256": inh_meas["execution"]["mask_sha256"],
                **inh_scored,
                "ppl": round(inh_meas["scores"]["ppl"], 5),
                "sym_kl": round(inh_meas["scores"]["sym_kl"], 6),
                "final_hidden_rel_l2": round(inh_meas["scores"]["final_hidden_rel_l2"], 6),
                **inh_diag,
            }
            report["inherited_anchor"] = inherited_eval
            print(
                f"Inherited anchor ({inherited_ctx['parent']['id']}): score={inherited_eval['score_vs_wanda']:.5f} "
                f"pass={inherited_eval['guardrail_pass']} sym_r={inherited_eval['sym_kl_ratio']:.4f} "
                f"drift_r={inherited_eval['hidden_drift_ratio']:.4f} ppl={inherited_eval['ppl']:.4f}",
                flush=True,
            )

        (output / "task.txt").write_text(
            prompt(source, anchor, config, max_trials, inherited_ctx=inherited_ctx, inherited_eval=inherited_eval),
            encoding="utf-8",
        )
        editor = target if args.editor == "sparse" else _load_model(checkpoint, args.editor_device or args.device)[0]
        report.update(
            status="editing", parent_scores=parent_scores,
            calibration_sha256=observed.calibration_sha256,
            preparation_seconds=perf_counter() - start,
        )
        write_json(output / "summary.json", report)
        print(f"{args.editor} editor ready (gen={args.generation}, inherited={bool(inherited_eval)}).", flush=True)

        s_tools = session_tools(target, parent, tokens, teacher, parent_blocks, reference_mask, anchor, inherited_eval, config, output, report, w_dev, max_trials)
        report["editor_mode"] = args.editor_mode
        if args.editor_mode == "best_of_k":
            eval_fn = s_tools["eval_policy_fast"][1]
            def _cleanup_prev():
                for t in report["trials"]:
                    for fn in ("masks.partial.bin", "masks.bin"):
                        (output / t["policy_id"] / "candidate" / fn).unlink(missing_ok=True)
            report["selection"] = run_best_of_k_session(
                editor=editor, tokenizer=tokenizer, target=target, observed=observed, parent=parent,
                eval_policy_fn=eval_fn, cleanup_fn=_cleanup_prev,
                config=config, source=source, anchor=anchor,
                inherited_ctx=inherited_ctx, inherited_eval=inherited_eval,
                output=output, report=report,
                max_trials=max_trials,
                samples_per_round=args.samples_per_round,
                evals_per_round=args.evals_per_round,
                temperature=args.temperature,
            )
        else:
            capped_obs = _cap_observation_tools(observed.tools(), MAX_OBSERVE_CALLS)
            tools = {**capped_obs, **s_tools}
            raw_sel = run_editor_session(
                editor, tokenizer, [{"role": "user", "content": (output / "task.txt").read_text(encoding="utf-8")}],
                tools, reject_text, output, submission_tool="submit_policy",
                submission_reminder="Choose one guardrail-passing measured policy with submit_policy (or 'inherited'/'wanda') and include a concise 1-sentence lesson.",
                **SESSION,
            )
            if args.deterministic_gate:
                gated = select_best_deterministic(report, inherited_eval)
                gated["editor_raw_selection"] = raw_sel
                if raw_sel.get("lesson"):
                    gated["lesson"] = raw_sel["lesson"]
                report["selection"] = gated
            else:
                report["selection"] = raw_sel

        if args.gate is not None:
            report["status"] = "final_eval"
            write_json(output / "summary.json", report)
            report["final_gate_eval"] = _run_final_gate_eval(
                target, tokenizer, parent, config, output,
                report["selection"]["policy_id"], reference_mask, args.gate, w_dev,
            )

        # Save updated history archive for next generation
        sel_id = report["selection"]["policy_id"]
        if sel_id == "wanda":
            win_code, win_based, win_metrics = source, "wanda", {"score_vs_wanda": 1.0}
        elif sel_id == "inherited":
            win_code = (output / "inherited" / "policy.py").read_text(encoding="utf-8")
            win_based = inherited_ctx["parent"]["id"]
            win_metrics = inherited_eval
        else:
            win_code = (output / sel_id / "policy.py").read_text(encoding="utf-8")
            win_trial = next(t for t in report["trials"] if t["policy_id"] == sel_id)
            win_based = win_trial.get("based_on", "inherited" if inherited_eval else "wanda")
            win_metrics = win_trial.get("feedback", {})
        if report.get("final_gate_eval") and "selected" in report["final_gate_eval"]:
            sg = report["final_gate_eval"]["selected"]
            if "wikitext2" in sg:
                win_metrics = {**win_metrics, "gate_wikitext2_ppl": sg["wikitext2"]["ppl"], "gate_mean_acc": sg["mean_accuracy"]}

        # Pick 1 distinct runner-up inspiration if another passing trial exists
        alt_entry = None
        measured_others = [
            t for t in report["trials"]
            if t["status"] == "measured" and t["policy_id"] != sel_id
            and (t.get("feedback") or {}).get("guardrail_pass")
        ]
        if measured_others:
            best_alt = min(measured_others, key=lambda t: t["feedback"]["score_vs_wanda"])
            alt_entry = {
                "id": f"g{args.generation}_{best_alt['policy_id']}",
                "based_on": best_alt.get("based_on", "wanda"),
                "summary": best_alt.get("hypothesis", ""),
                "code": (output / best_alt["policy_id"] / "policy.py").read_text(encoding="utf-8"),
                "metrics": best_alt.get("feedback", {}),
            }

        updated_hist = append_generation(
            history,
            gen=args.generation,
            editor=args.editor,
            editor_sparsity=0.0 if args.editor == "dense" else config["context"]["parent_sparsity"],
            winner={
                "id": f"g{args.generation}_{sel_id}",
                "based_on": win_based,
                "summary": report["selection"]["reason"][:240],
                "code": win_code,
                "metrics": win_metrics,
            },
            alt=alt_entry,
            lesson=report["selection"].get("lesson", ""),
        )
        save_history(output / "history_updated.json", updated_hist)
        report["status"] = "completed"
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        report["seconds"] = perf_counter() - start
        write_json(output / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--editor", choices=("dense", "sparse"), required=True)
    parser.add_argument("--generation", type=int, default=2)
    parser.add_argument("--history", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--editor-device")
    parser.add_argument("--worker-device")
    parser.add_argument("--max-trials", type=int, default=MAX_TRIALS)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--feedback", type=Path, required=True)
    parser.add_argument("--editor-mode", choices=("multiturn", "best_of_k"), default="multiturn")
    parser.add_argument("--samples-per-round", type=int, default=4)
    parser.add_argument("--evals-per-round", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--deterministic-gate", action="store_true")
    parser.add_argument("--gate", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
