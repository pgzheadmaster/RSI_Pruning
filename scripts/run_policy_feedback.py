"""Compare editor checkpoints using the same parent and measured policy feedback."""

import argparse
from hashlib import sha256 as hash_bytes
import math
from pathlib import Path
from subprocess import TimeoutExpired
from time import perf_counter

import torch

from diagnosis.editor_session import run_editor_session
from diagnosis.observe_tools import ObservationTools, _tool
from diagnosis.validator import _compile_program
from pruning.benchmark_data import sha256
from pruning.evaluation import _load_model
from pruning.live_programs import read_json, write_json
from pruning.packed import PackedParent
from pruning.policy_evaluation import evaluate_policy, proxy_metrics


MAX_TRIALS = 4
SESSION = {
    "enable_thinking": True, "max_new_tokens": 8192, "max_generated_tokens": 24576,
    "max_turns": 28, "max_tool_calls": 32, "timeout_seconds": 4500,
}


def prompt(source, reference, config):
    low, high = config["bounds"]
    return f"""Design a complete unstructured pruning policy for the observed 25%-sparse Ornith parent.
The target is 50% cumulative sparsity. Every trial starts from the same parent. Remaining weights
keep their original values. The Harness projects the proposed module rates to the exact global count
within cumulative module bounds [{low}, {high}], respects the parent mask, and distributes group
budgets proportionally to live capacity. It removes the lowest scoring live weights in each group.

Wanda with uniform allocation and row-wise comparison gives KL {reference['relative_kl']:.8f}
and proxy PPL {reference['ppl']:.8f}. Both metrics are lower-is-better. KL compares the candidate's
next-token distribution with the 25%-sparse parent's. Both use the same fixed C4 proxy panel.
Here is the working reference program:

{source.strip()}

Use list_modules, get_module_stats, and inspect to examine the parent when helpful. Inspect accepts
small tensor calculations returning a number or dictionary. Use known fields directly. For example,
`return {{"input_cv": (input_l2.std() / input_l2.mean().clamp_min(1e-8)).item()}}`.
The tools and policy see the 25%-sparse parent. W has shape [out_features, in_features].
Use input_l2.unsqueeze(0) to scale its input columns or output_l2.unsqueeze(1) to scale its output rows.
api.weight(module) returns the current masked weight, api.parent_mask(module) the boolean keep mask,
and api.structure(module) includes the channel norms, weight_shape, weight_count, parent_pruned,
parent_sparsity, layer_type, and block_index. torch and basic Python operations are available.
Use tensor operations and direct field reads in the worker. Generic Python introspection,
print, isinstance, and try/except are unavailable. Return a finite score per weight,
a dictionary of proposed cumulative rates in [0, 1], and a group rule for each module. Group rules
can be 'rowwise', 'columnwise', 'global', or disjoint slice groups such as {{'slice': [r0, r1, c0, c1]}}
whose union covers all live weights. Prefer compact slices for custom groups.

After a brief inspection, use eval_policy_fast with the whole program to measure a first candidate.
Explore up to four complete policies. Start with a concrete change worth testing, then use the
measured results to decide what to revise or preserve. State your hypothesis with each trial when possible.
Changing one main thing can make a comparison easier to interpret. The three policy functions can be revised
together when your hypothesis requires it. Report any tradeoff between KL and proxy PPL.
Use submit_policy in its own turn to choose a measured policy ID. You may keep 'wanda' if your
measured alternatives are worse. Keep tool calls and analysis focused so you can use the trial budget.
"""


def deltas(scores, previous):
    return {metric: scores[metric] - previous[metric] for metric in ("relative_kl", "ppl")}


def session_tools(target, parent, tokens, teacher, config, output, report):
    trials = report["trials"]
    reference = report["reference"]

    def eval_policy_fast(code, hypothesis=""):
        source = code.strip() + "\n"
        if len(source) > 20_000:
            raise ValueError("Keep the complete policy under 20,000 characters.")
        _compile_program(source, "policy", policy=True)
        digest = hash_bytes(source.encode()).hexdigest()
        for trial in trials:
            if trial["policy_sha256"] == digest:
                if trial["status"] == "measured":
                    return {**trial["feedback"], "cached": True, "trials_remaining": MAX_TRIALS - len(trials)}
                raise ValueError("This policy already failed. Revise its code before trying it again.")
        if len(trials) >= MAX_TRIALS:
            raise ValueError("The four full trial attempts have been used. Choose a measured policy.")

        policy_id = f"v{len(trials) + 1}"
        folder = output / policy_id
        folder.mkdir()
        program = folder / "policy.py"
        program.write_text(source, encoding="utf-8", newline="\n")
        trial = {"policy_id": policy_id, "policy_sha256": digest, "hypothesis": hypothesis, "status": "running"}
        trials.append(trial)
        write_json(output / "summary.json", report)
        print(f"{policy_id}: measuring full policy", flush=True)

        try:
            measured = evaluate_policy(target, parent, tokens, teacher, {**config, "policy": str(program)}, folder)
        except (TimeoutExpired, RuntimeError) as error:
            worker_failed = isinstance(error, TimeoutExpired) or str(error).startswith("The policy CPU worker failed.")
            if not worker_failed:
                raise
            worker_log = (folder / "worker.log").read_text(encoding="utf-8", errors="replace").splitlines()
            detail = worker_log[-1] if worker_log and not isinstance(error, TimeoutExpired) else str(error)
            trial.update(status="failed", error=detail)
            write_json(output / "summary.json", report)
            print(f"{policy_id}: {detail}", flush=True)
            raise ValueError(f"{policy_id}: {detail}") from error
        except ValueError as error:
            raise RuntimeError(f"{policy_id}: evaluation failed: {error}") from error
        finally:
            # Keep programs, exact mask digests, and measurements within the disk budget.
            for filename in ("masks.partial.bin", "masks.bin"):
                (folder / "candidate" / filename).unlink(missing_ok=True)

        execution = measured["execution"]
        scores = measured["scores"]
        previous = next((item["feedback"] for item in reversed(trials[:-1]) if item["status"] == "measured"), None)
        matches = [item["policy_id"] for item in trials[:-1] if item.get("mask_sha256") == execution["mask_sha256"]]
        if execution["mask_sha256"] == reference["mask_sha256"]:
            matches.insert(0, "wanda")
        rates = execution["executed_sparsities"]
        feedback = {
            "policy_id": policy_id, "relative_kl": scores["relative_kl"], "ppl": scores["ppl"],
            "delta_vs_wanda": deltas(scores, reference),
            "previous_trial": previous["policy_id"] if previous else None,
            "delta_vs_previous_trial": deltas(scores, previous) if previous else None,
            "same_mask_as": matches, "trials_remaining": MAX_TRIALS - len(trials),
            "executed_sparsity_range": [min(rates.values()), max(rates.values())],
            "module_counts_at_bounds": [len(execution["at_lower_bound"]), len(execution["at_upper_bound"])],
            "modules_with_non_rowwise_grouping": len(execution["groups"]["changed_modules"]),
        }
        write_json(folder / "measurement.json", {**measured, "mask_storage": "released_after_evaluation"})
        trial.update(status="measured", mask_sha256=execution["mask_sha256"], feedback=feedback,
                     seconds=measured["seconds"]["total"], parent_restored=measured["parent_restored"])
        write_json(output / "summary.json", report)
        print(f"{policy_id}: KL={scores['relative_kl']:.8f} PPL={scores['ppl']:.8f}", flush=True)
        return feedback

    def submit_policy(policy_id, reason):
        ids = {trial["policy_id"] for trial in trials if trial["status"] == "measured"}
        if not ids:
            raise ValueError("Measure a complete policy with eval_policy_fast before making a selection.")
        if policy_id not in ids | {"wanda"}:
            raise ValueError("Use a measured policy ID: " + ", ".join(sorted(ids | {"wanda"})))
        return {"policy_id": policy_id, "reason": reason}

    return {
        "eval_policy_fast": _tool(eval_policy_fast, "Measure one complete policy's actual full-model KL and proxy PPL.",
                                  {"code": {"type": "string"}, "hypothesis": {"type": "string"}}, ("code",)),
        "submit_policy": _tool(submit_policy, "Choose a previously measured policy or retain the Wanda reference.",
                               {"policy_id": {"type": "string"}, "reason": {"type": "string"}}, ("policy_id", "reason")),
    }


def reject_text(_text):
    raise ValueError("Use eval_policy_fast to measure a program or submit_policy to finish.")


def run(args):
    start = perf_counter()
    output = args.output.resolve()
    output.mkdir(parents=True)
    archived = read_json(args.reference / "summary.json")
    config = read_json(args.reference / "execution_input.json")
    source = (args.reference / "policy.py").read_text(encoding="utf-8")
    previous = read_json(args.feedback / "summary.json")
    parent = PackedParent(config["parent_mask_manifest"], verify=True)
    proxy_file = args.feedback / "proxy_input_ids.pt"
    proxy_digest = sha256(proxy_file)
    weights = sum(module["weight_count"] for module in config["modules"].values())
    if (not archived["checks"] or not all(archived["checks"].values())
            or parent.digest != archived["execution"]["parent_mask_sha256"]
            or parent.digest != previous["parent"]["mask_sha256"]
            or parent.pruned * 4 != weights or config["target_pruned"] * 2 != weights
            or proxy_digest != archived["proxy_token_sha256"] or proxy_digest != previous["proxy"]["token_sha256"]
            or sha256(args.reference / "policy.py") != archived["execution"]["policy_sha256"]):
        raise ValueError("The archived reference, feedback panel and 25% parent must match.")
    tokens = torch.load(proxy_file, map_location="cpu", weights_only=True)
    if (tokens.shape != (previous["proxy"]["sequence_count"], previous["proxy"]["sequence_length"])
            or tokens.dtype != torch.long):
        raise ValueError("Feedback tokens differ from the recorded panel dimensions or dtype.")
    reference = {**archived["scores"], "mask_sha256": archived["execution"]["mask_sha256"]}
    report = {
        "editor": args.editor, "target_pruned": config["target_pruned"], "parent_mask_sha256": parent.digest,
        "module_count": len(config["modules"]), "bounds": config["bounds"], "reference": reference,
        "proxy_token_sha256": proxy_digest, "observe": config["observed"],
        "trial_budget": MAX_TRIALS, "editor_budget": SESSION, "status": "preparing", "trials": [],
    }
    write_json(output / "summary.json", report)
    (output / "task.txt").write_text(prompt(source, reference, config), encoding="utf-8")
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
        parent_scores, teacher = proxy_metrics(target, tokens)
        if not math.isclose(parent_scores["ppl"], archived["parent_scores"]["ppl"], abs_tol=1e-4):
            raise ValueError("The unmodified parent does not reproduce its archived proxy PPL.")
        editor = target if args.editor == "sparse" else _load_model(checkpoint, args.editor_device or args.device)[0]
        report.update(status="editing", parent_scores=parent_scores, calibration_sha256=observed.calibration_sha256,
                      preparation_seconds=perf_counter() - start)
        write_json(output / "summary.json", report)
        print(f"{args.editor} editor ready. Parent proxy PPL={parent_scores['ppl']:.8f}", flush=True)
        tools = {**observed.tools(), **session_tools(target, parent, tokens, teacher, config, output, report)}
        report["selection"] = run_editor_session(
            editor, tokenizer, [{"role": "user", "content": (output / "task.txt").read_text(encoding="utf-8")}],
            tools, reject_text, output, submission_tool="submit_policy",
            submission_reminder="Choose one measured policy with submit_policy and give its measured rationale.", **SESSION,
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
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--feedback", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
