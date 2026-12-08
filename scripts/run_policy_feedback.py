"""Stage-1 clean unified-policy feedback runner (mask-only, non-evolutionary) with 2-axis normalized validation, observe cap, and Gate eval."""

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

from diagnosis.editor_session import run_editor_session
from diagnosis.observe_tools import ObservationTools, _tool
from diagnosis.validator import _compile_program
from pruning.benchmark_data import sha256
from pruning.evaluation import _load_model, temporary_masks
from pruning.gate_metrics import GateMetrics
from pruning.live_programs import read_json, write_json
from pruning.packed import PackedParent
from pruning.policy_evaluation import evaluate_policy, proxy_metrics


MAX_TRIALS = 6
MAX_OBSERVE_CALLS = 6
GUARDRAIL_TOL = 1.01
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


def prompt(source, anchor, config, max_trials):
    low, high = config["bounds"]
    return f"""Design a complete unstructured pruning policy (mask-only, no weight value updates) for the observed 25%-sparse Ornith parent.
The target is 50% cumulative sparsity. Every trial starts from the same 25%-sparse parent.
The Harness projects proposed cumulative module sparsities to the exact global target within bounds [{low}, {high}],
respects the parent mask monotonically, and removes the lowest scoring live weights in each group.

=== Objective & Anti-Collapse Validation (Anchored to Uniform Row-wise Wanda = 1.0000) ===
Every policy is evaluated on the same fixed held-out unlabeled C4 proxy panel along TWO orthogonal axes:
  1. Output Distribution Fidelity (`sym_kl` = 0.5 * (forward_KL + reverse_KL)):
     Balances fluency (forward KL / PPL) and mode fidelity (reverse KL, penalizing overconfident wrong predictions).
  2. Internal Representation Fidelity (`hidden_drift` = final block relative L2 drift vs 25% parent):
     Prevents distorting internal attention/hidden geometry just to hack raw PPL.

Primary score (LOWER IS BETTER; Uniform Row-wise Wanda = 1.0000):
  score_vs_wanda = 0.5 * (sym_kl / wanda_sym_kl) + 0.5 * (hidden_drift / wanda_hidden_drift)

Guardrail (`guardrail_pass` must be True to count as a clean win):
  Neither `ppl`, `sym_kl`, nor `hidden_drift` may regress by more than +1% vs Wanda (ratio <= 1.01).

Wanda Reference Anchor:
  score_vs_wanda = 1.000000
  sym_kl         = {anchor['sym_kl']:.6f}  (fwd_kl={anchor['relative_kl']:.6f}, rev_kl={anchor['reverse_kl']:.6f})
  proxy_ppl      = {anchor['ppl']:.6f}
  hidden_drift   = {anchor['final_hidden_rel_l2']:.6f}

Reference program:
```python
{source.strip()}
```

=== Available Observation Tools (Max {MAX_OBSERVE_CALLS} calls total) ===
- `summarize_all_modules(sort_by=..., top_k=4)`: ONE-CALL overview of all 248 modules grouped by family
  (`linear_attn`, `self_attn`, `mlp`) and component (`linear_attn.in_proj_a`, `linear_attn.in_proj_qkv`,
  `self_attn.q_proj`, `mlp.down_proj`, etc.), plus top/bottom modules by `wanda_50_recon_rel_err`,
  `wanda_outlier_ratio_5x`, `wanda_outlier_ratio_10x`, `input_cv`, `output_cv`, or `weight_std`. Call this first!
- `list_modules`, `get_module_stats`, `inspect`: inspect specific modules if needed (keep total observations <= {MAX_OBSERVE_CALLS}).

=== Available Policy API & Low-Barrier `ops` Primitives ===
Inside `policy.py`, `torch`, `math`, and `ops` are preloaded (no `print`, `isinstance`, or `try/except`).
`W = api.weight(module)` has shape `[out_features, in_features]`. `api.parent_mask(module)` is boolean keep mask.
`info = api.structure(module)` provides:
- Channel vectors: `input_l2` [in], `output_l2` [out], `input_l1` [in], `input_max` [in], `input_std` [in],
  `weight_row_l1` [out], `weight_col_l1` [in]
- Fast module scalars (usable inside `allocate_sparsity` without loading weights):
  `module_family` ('linear_attn'/'self_attn'/'mlp'), `component` (exact 'family.name' matching summarize_all_modules, e.g. 'mlp.up_proj'),
  `block_index` (0..31), `layer_type`, `weight_shape`, `weight_count`, `parent_pruned`, `parent_sparsity`,
  `input_cv`, `output_cv`, `input_max_over_mean`, `wanda_outlier_ratio_5x`, `wanda_outlier_ratio_10x`,
  `weight_abs_mean`, `weight_std`, `wanda_50_recon_rel_err`

Shape-safe `ops` helpers:
- `ops.scale_cols(M, vec)` / `ops.scale_rows(M, vec)`: shape-checked column/row scaling
- `ops.row_normalize(M, eps=1e-8)` / `ops.col_normalize(M, eps=1e-8)`: L1 row/col relative normalization
- `ops.zscore_dict(d)` / `ops.rank_dict(d)`: normalize a `{{module: scalar}}` dict
- `ops.allocate_from_sensitivity(modules, sens_dict, target_sparsity, strength=0.04, lower={low}, upper={high}, use_rank=False)`:
  maps HIGHER sensitivity -> LOWER sparsity (protects fragile modules) and LOWER sensitivity -> HIGHER sparsity.

=== Key Guidance ===
1. Explore genuinely distinct levers across up to {max_trials} `eval_policy_fast` trials:
   - `score_weights`: try relative row/col weight importance (e.g. combining `ops.row_normalize(W.abs())` + `ops.col_normalize(W.abs())` with input activation norms), or activation exponent tuning (`input_l2.pow(alpha)`), or combining `input_l2` with `input_max`/`input_std`.
   - `allocate_sparsity`: balance BOTH output distribution (`sym_kl`) AND internal representation (`hidden_drift`) — consider block depth (`block_index`, e.g. early/late blocks), outlier ratio (`wanda_outlier_ratio_5x`), and hybrid component roles (note `self_attn` and `in_proj_a/b` have tiny parameter share, so protecting them costs very little MLP budget!).
   - `get_grouping`: `'rowwise'`, `'columnwise'`, `'global'`, or disjoint slice dicts.
2. INVARIANCE WARNING: Under `'rowwise'` grouping, multiplying/dividing a score matrix by any positive row-only
   vector (like `output_l2`) does NOT change rowwise ranking. Check `mask_diff_rate_vs_wanda` to confirm real changes.
3. Keep each turn's reasoning concise (1-2 focused paragraphs) before calling a tool.
4. Finish by calling `submit_policy(policy_id, reason)` in its own turn to pick your best guardrail-passing policy
   with the lowest `score_vs_wanda` (or `'wanda'` if no measured trial beats 1.0000 cleanly).
"""


def session_tools(target, parent, tokens, teacher, parent_blocks, reference_mask, anchor, config, output, report, worker_device, max_trials):
    trials = report["trials"]
    prev_mask_holder = {"path": None}

    def eval_policy_fast(code, hypothesis=""):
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
        trial = {"policy_id": policy_id, "policy_sha256": digest, "hypothesis": hypothesis, "status": "running"}
        trials.append(trial)
        write_json(output / "summary.json", report)
        print(f"{policy_id}: measuring full policy ({hypothesis[:80]})", flush=True)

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
            if prev_mask_holder["path"]:
                prev_dir = Path(prev_mask_holder["path"]).parent
                for filename in ("masks.partial.bin", "masks.bin"):
                    (prev_dir / filename).unlink(missing_ok=True)
            cand_json = folder / "candidate" / "masks.json"
            cand_bin = folder / "candidate" / "masks.bin"
            if cand_json.is_file() and cand_bin.is_file():
                prev_mask_holder["path"] = str(cand_json)
            else:
                prev_mask_holder["path"] = None

        execution = measured["execution"]
        scores = measured["scores"]
        sym_ratio = scores["sym_kl"] / anchor["sym_kl"]
        drift_ratio = scores["final_hidden_rel_l2"] / anchor["final_hidden_rel_l2"]
        ppl_ratio = scores["ppl"] / anchor["ppl"]
        score_vs_wanda = 0.5 * sym_ratio + 0.5 * drift_ratio
        guardrail_pass = (ppl_ratio <= GUARDRAIL_TOL) and (sym_ratio <= GUARDRAIL_TOL) and (drift_ratio <= GUARDRAIL_TOL)

        matches = [item["policy_id"] for item in trials[:-1] if item.get("mask_sha256") == execution["mask_sha256"]]
        if execution["mask_sha256"] == anchor["mask_sha256"]:
            matches.insert(0, "wanda")
        rates = execution["executed_sparsities"]
        diag = _summarize_sparsity_and_drift(rates, config["modules"], scores.get("block_drift"))

        diff_w = measured.get("diff_vs_wanda") or {}
        diff_rate_w = round(float(diff_w.get("diff_rate", -1.0)), 6)
        feedback = {
            "policy_id": policy_id,
            "score_vs_wanda": round(score_vs_wanda, 6),
            "guardrail_pass": guardrail_pass,
            "sym_kl_ratio": round(sym_ratio, 6),
            "hidden_drift_ratio": round(drift_ratio, 6),
            "ppl_ratio": round(ppl_ratio, 6),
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
            notes.append("Near-identical mask to Wanda (<0.2% weights differ). Try genuine scoring or non-uniform allocation.")
        if not guardrail_pass:
            bad = []
            if ppl_ratio > GUARDRAIL_TOL:
                bad.append(f"ppl +{(ppl_ratio - 1)*100:.2f}%")
            if sym_ratio > GUARDRAIL_TOL:
                bad.append(f"sym_kl +{(sym_ratio - 1)*100:.2f}%")
            if drift_ratio > GUARDRAIL_TOL:
                bad.append(f"hidden_drift +{(drift_ratio - 1)*100:.2f}%")
            notes.append("GUARDRAIL FAILED (" + ", ".join(bad) + " vs Wanda). Rebalance before pushing further.")
        if notes:
            feedback["diagnostic_note"] = " ".join(notes)

        write_json(folder / "measurement.json", {**measured, "mask_storage": "released_after_next_trial"})
        trial.update(
            status="measured", mask_sha256=execution["mask_sha256"], feedback=feedback,
            seconds=measured["seconds"]["total"], parent_restored=measured["parent_restored"],
        )
        write_json(output / "summary.json", report)
        print(
            f"{policy_id}: score={score_vs_wanda:.5f} pass={guardrail_pass} "
            f"(sym_r={sym_ratio:.4f}, drift_r={drift_ratio:.4f}, ppl={scores['ppl']:.4f}) "
            f"diffW={diff_rate_w:.4f} time={measured['seconds']['total']:.1f}s",
            flush=True,
        )
        return feedback

    def submit_policy(policy_id, reason):
        ids = {trial["policy_id"] for trial in trials if trial["status"] == "measured"}
        if not ids:
            raise ValueError("Measure a complete policy with eval_policy_fast before making a selection.")
        if policy_id not in ids | {"wanda"}:
            raise ValueError("Use a measured policy ID: " + ", ".join(sorted(ids | {"wanda"})))
        if prev_mask_holder["path"]:
            prev_dir = Path(prev_mask_holder["path"]).parent
            for filename in ("masks.partial.bin", "masks.bin"):
                (prev_dir / filename).unlink(missing_ok=True)
            prev_mask_holder["path"] = None
        return {"policy_id": policy_id, "reason": reason}

    return {
        "eval_policy_fast": _tool(
            eval_policy_fast,
            "Measure one complete policy's normalized score_vs_wanda (sym_kl + hidden_drift), guardrail_pass, mask diff, and block drift.",
            {"code": {"type": "string"}, "hypothesis": {"type": "string"}}, ("code",),
        ),
        "submit_policy": _tool(
            submit_policy,
            "Choose a previously measured policy ID or 'wanda' to finish.",
            {"policy_id": {"type": "string"}, "reason": {"type": "string"}}, ("policy_id", "reason"),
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
        sel_policy = output / selected_id / "policy.py"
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
    weights_total = sum(module["weight_count"] for module in config["modules"].values())
    if (
        not archived["checks"] or not all(archived["checks"].values())
        or parent.digest != archived["execution"]["parent_mask_sha256"]
        or parent.digest != previous["parent"]["mask_sha256"]
        or parent.pruned * 4 != weights_total or config["target_pruned"] * 2 != weights_total
        or proxy_digest != archived["proxy_token_sha256"] or proxy_digest != previous["proxy"]["token_sha256"]
    ):
        raise ValueError("The archived reference, feedback panel and 25% parent must match.")

    tokens = torch.load(proxy_file, map_location="cpu", weights_only=True)
    max_trials = args.max_trials
    report = {
        "editor": args.editor, "target_pruned": config["target_pruned"], "parent_mask_sha256": parent.digest,
        "module_count": len(config["modules"]), "bounds": config["bounds"],
        "proxy_token_sha256": proxy_digest, "observe": config["observed"],
        "trial_budget": max_trials, "observe_budget": MAX_OBSERVE_CALLS,
        "guardrail_tol": GUARDRAIL_TOL, "editor_budget": SESSION, "status": "preparing", "trials": [],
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
        if observed.parent.digest != parent.digest:
            raise ValueError("The editor's observations differ from the actual 25% parent.")
        for name, row in observed.rows.items():
            row.update(config["modules"][name])

        parent_scores, teacher, parent_blocks = proxy_metrics(target, tokens, drift_windows=4)
        if not math.isclose(parent_scores["ppl"], archived["parent_scores"]["ppl"], abs_tol=1e-4):
            raise ValueError("The unmodified parent does not reproduce its archived proxy PPL.")

        # Measure exact Wanda reference anchor on the same tokens & parent_blocks (~12s)
        weights = {name: target.get_submodule(name).weight for name in parent.modules}
        with temporary_masks(weights, reference_mask, parent=parent):
            wanda_scores, _ = proxy_metrics(target, tokens, teacher, parent_blocks=parent_blocks)
        anchor = {**wanda_scores, "mask_sha256": reference_mask.digest}
        anchor.pop("block_drift", None)
        report["reference"] = anchor
        (output / "task.txt").write_text(prompt(source, anchor, config, max_trials), encoding="utf-8")

        editor = target if args.editor == "sparse" else _load_model(checkpoint, args.editor_device or args.device)[0]
        report.update(
            status="editing", parent_scores=parent_scores,
            calibration_sha256=observed.calibration_sha256,
            preparation_seconds=perf_counter() - start,
        )
        write_json(output / "summary.json", report)
        print(
            f"{args.editor} editor ready. Wanda anchor: sym_kl={anchor['sym_kl']:.6f} "
            f"(fwd={anchor['relative_kl']:.6f}, rev={anchor['reverse_kl']:.6f}) "
            f"ppl={anchor['ppl']:.5f} hidden_drift={anchor['final_hidden_rel_l2']:.6f}",
            flush=True,
        )

        w_dev = args.worker_device or args.device
        capped_obs = _cap_observation_tools(observed.tools(), MAX_OBSERVE_CALLS)
        tools = {
            **capped_obs,
            **session_tools(target, parent, tokens, teacher, parent_blocks, reference_mask, anchor, config, output, report, w_dev, max_trials),
        }
        report["selection"] = run_editor_session(
            editor, tokenizer, [{"role": "user", "content": (output / "task.txt").read_text(encoding="utf-8")}],
            tools, reject_text, output, submission_tool="submit_policy",
            submission_reminder="Choose one guardrail-passing measured policy with submit_policy (or 'wanda') and give its rationale.",
            **SESSION,
        )

        if args.gate is not None:
            report["status"] = "final_eval"
            write_json(output / "summary.json", report)
            report["final_gate_eval"] = _run_final_gate_eval(
                target, tokenizer, parent, config, output,
                report["selection"]["policy_id"], reference_mask, args.gate, w_dev,
            )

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
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--editor-device")
    parser.add_argument("--worker-device")
    parser.add_argument("--max-trials", type=int, default=MAX_TRIALS)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--feedback", type=Path, required=True)
    parser.add_argument("--gate", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
