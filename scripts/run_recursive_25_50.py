"""Run exactly one 25% RSI generation followed by matched 50% branches."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


@contextmanager
def locked(path):
    with path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def execute(command, gpu, log, root):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONPATH": str(root / "src"),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
           "TOKENIZERS_PARALLELISM": "false"}
    with log.open("w", encoding="utf-8") as stream:
        return subprocess.run([sys.executable, "-u", "-m", *map(str, command)], cwd=root,
                              env=env, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode


def selection(output, rate):
    return output / f"s{int(rate * 100):02d}/p2-candidates/selection.json"


def run_branch(root, output, observe, gate, rate, method, gpu):
    output.mkdir(parents=True, exist_ok=True)
    result = (selection(output, rate) if method == "rsi"
              else output / f"s{int(rate * 100):02d}/evaluation.json")
    with locked(output / ".run.lock"):
        if result.is_file():
            return result, 0
        exit_file = output / "exit"
        if exit_file.is_file():
            return result, int(exit_file.read_text().strip()) or 66
        invocation = ["pruning.live_compare", "--method", method, "--observed", observe,
                      "--gate", gate, "--output", output, "--rates", rate]
        if method == "rsi":
            invocation.append("--p2-candidates")
            if (output / "p1-budget-recovery.json").is_file():
                invocation.append("--p1-normalize-proposals")
        status = execute(invocation, gpu, output / "runtime.log", root)
        exit_file.write_text(f"{status}\n", encoding="utf-8")
        return result, status or (0 if result.is_file() else 66)


def recover_p2(source, output, rate):
    sub = Path(f"s{int(rate * 100):02d}")
    events_path = source / sub / "p2-candidates/logs/editor_events.jsonl"
    if not events_path.is_file():
        raise RuntimeError(f"A diagnosis or allocation stage failed; see {source / 'runtime.log'}.")
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    exhausted = any(e.get("action") == "session" and e.get("status") == "exhausted" for e in events)
    handoff = source / "p2_handoff.json"
    if handoff.is_file() and read(handoff).get("reason") == "thinking_turn_limit":
        generations = events_path.with_name("editor_generations.jsonl")
        turns = [json.loads(line) for line in generations.read_text(encoding="utf-8").splitlines()]
        exhausted = exhausted or any(t.get("enable_thinking") and t["generated_tokens"] == t["max_new_tokens"]
                                    and "</think>" not in t["raw"] for t in turns)
    accepted = any(e.get("action") == "submit" and e.get("status") == "accepted" for e in events)
    evidence = [e for e in events if e.get("action") == "tool_result" and e.get("status") == "accepted"]
    if not exhausted or accepted or not any(e["tool"] == "compare_grouping" for e in evidence):
        raise RuntimeError(f"The failure cannot be recovered with saved P2 trials; see {source / 'runtime.log'}.")
    stage = output / sub / "p2-candidates"
    stage.mkdir(parents=True, exist_ok=True)
    with locked(output / ".run.lock"):
        for relative in (Path("d1"), Path("d2"), sub / "p1"):
            if not (source / relative / "report.json").is_file():
                raise RuntimeError(f"Missing accepted prerequisite {relative} in {source}.")
            if not (output / relative).exists():
                (output / relative).symlink_to(source / relative, target_is_directory=True)
        recovery = source / "p1-budget-recovery.json"
        if recovery.is_file():
            write(output / recovery.name, read(recovery))
        resume = stage / "resume_observations.json"
        value = {"source_log": str(events_path), "evidence": evidence}
        if resume.is_file() and read(resume) != value:
            raise ValueError("Existing resumption belongs to different evidence.")
        if not resume.is_file():
            write(resume, value)


def prepare_d2_retry(source, target):
    events_path = source / "d2/logs/editor_events.jsonl"
    if not (source / "d1/report.json").is_file() or (source / "d2/report.json").is_file() or not events_path.is_file():
        return False
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    if not any(e.get("action") == "session" and e.get("status") == "exhausted" for e in events):
        return False
    if not any("one scalar or one sensitivity score" in e.get("error", "") for e in events):
        return False
    folder = target / "d2"
    folder.mkdir(parents=True, exist_ok=True)
    with locked(target / ".run.lock"):
        if not (target / "d1").exists():
            (target / "d1").symlink_to(source / "d1", target_is_directory=True)
        resume = folder / "resume_evidence.json"
        evidence = [e for e in events if e.get("action") == "tool_result" and e.get("status") == "accepted"]
        if resume.is_file() and read(resume) != evidence:
            raise ValueError("D2 retry refers to different saved evidence.")
        if not resume.is_file():
            write(resume, evidence)
    return True


def prepare_p1_replay(source, target, rate):
    relative = Path(f"s{int(rate * 100):02d}/p1")
    events_path = source / relative / "logs/editor_events.jsonl"
    if not (source / "d2/report.json").is_file() or (source / relative / "report.json").is_file() or not events_path.is_file():
        return False
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    rejected = {e.get("turn") for e in events if "Proposed counts floor to" in e.get("error", "")}
    attempts = [e for e in events if e.get("action") == "tool_call" and e.get("tool") == "submit_program"
                and e.get("turn") in rejected and "api.round_counts" in e.get("arguments", {}).get("code", "")]
    if not attempts or not any(e.get("action") == "session" and e.get("status") == "exhausted" for e in events):
        return False
    picked = attempts[-1]
    stage = target / relative
    stage.mkdir(parents=True, exist_ok=True)
    with locked(target / ".run.lock"):
        for name in ("d1", "d2"):
            if not (target / name).exists():
                (target / name).symlink_to(source / name, target_is_directory=True)
        write(stage / "resume_evidence.json",
              [e for e in events if e.get("action") == "tool_result" and e.get("status") == "accepted"])
        write(stage / "resume_submission.json",
              {"source_log": str(events_path), "turn": picked["turn"], "arguments": picked["arguments"]})
        write(target / "p1-budget-recovery.json",
              {"source_log": str(events_path), "turn": picked["turn"],
               "method": "normalize_model_relative_additions_with_capacity_caps"})
    return True


def rsi(root, folder, observed, gate, rate, gpu):
    result, status = run_branch(root, folder, observed, gate, rate, "rsi", gpu)
    if not status:
        return result
    d2_retry = folder.with_name(folder.name + "-d2-retry")
    if prepare_d2_retry(folder, d2_retry):
        print(f"{folder.name} resuming D2 with the same editor, D1 and observed evidence", flush=True)
        folder = d2_retry
        result, status = run_branch(root, folder, observed, gate, rate, "rsi", gpu)
        if not status:
            return result
    p1_retry = folder.with_name(folder.name + "-p1-replay")
    if prepare_p1_replay(folder, p1_retry, rate):
        print(f"{folder.name} normalizes the editor's prior P1 allocation proportions", flush=True)
        folder = p1_retry
        result, status = run_branch(root, folder, observed, gate, rate, "rsi", gpu)
        if not status:
            return result
    resumed = folder.with_name(folder.name + "-submit")
    recover_p2(folder, resumed, rate)
    print(f"{folder.name} resuming P2 submission from its measured trials", flush=True)
    result, status = run_branch(root, resumed, observed, gate, rate, "rsi", gpu)
    if status:
        raise RuntimeError(f"P2 resubmission returned {status}; see {resumed / 'runtime.log'}.")
    return result


def winner(path):
    report = read(path)
    name = report["winner"]
    evaluation = Path(report["candidates"][name]["evaluation"])
    return name, evaluation, evaluation.parent / "masks.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpus", nargs=3, required=True, metavar=("RSI", "WANDA", "SPARSEGPT"))
    parser.add_argument("--existing-baselines", type=Path, help="Reuse archived one-shot 50% baselines from this run.")
    args = parser.parse_args()
    if len(set(args.gpus)) != 3 or not all(gpu.isdecimal() for gpu in args.gpus):
        parser.error("Provide three distinct numeric GPU slots.")
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve(strict=True)
    with locked(output / ".supervisor.lock"):
        try:
            run(root, output, args.gpus, args.existing_baselines)
        except Exception as error:
            write(output / "status.json", {"state": "failed", "error": str(error)})
            raise


def run(root, output, gpus, existing=None):
    dense = output / "observe-dense"
    gate = Path("/home/ljx/data/benchmark/gate")
    write(output / "status.json", {"state": "dense_to_25"})
    first = rsi(root, output / "g1", dense, gate, 0.25, gpus[0])
    candidate, evaluation, parent = winner(first)
    first_report, manifest = read(evaluation), read(parent)
    if manifest["pruned"] * 4 != first_report["weights"] or first_report["pruning"]["measured_sparsity"] != 0.25:
        raise ValueError("The selected first-generation mask is not exactly 25% sparse.")
    ancestry = {"candidate": candidate, "authored_by_editor": candidate != "c0",
                "selection": str(first), "evaluation": str(evaluation), "manifest": str(parent),
                "mask_sha256": manifest["mask_sha256"]}
    write(output / "parent-selection.json", ancestry)
    write(output / "status.json", {"state": "observe_25_percent_parent", "parent": ancestry})
    sparse = output / "observe-25"
    shared = read(dense / "observe_report.json")
    if not (sparse / "observe_report.json").is_file():
        status = execute(["observe.calibration", "--checkpoint", shared["checkpoint"], "--archive", shared["archive"],
                          "--output", sparse, "--parent-mask", parent, "--calibration-from", dense,
                          "--samples", shared["samples"], "--sequence-length", shared["sequence_length"],
                          "--seed", shared["seed"], "--batch-size", 2], gpus[0], output / "observe-25.log", root)
        if status:
            raise RuntimeError(f"Sparse Observe returned {status}; see {output / 'observe-25.log'}.")
    if read(sparse / "observe_report.json")["parent_mask_sha256"] != manifest["mask_sha256"]:
        raise ValueError("The fresh observation does not belong to the chosen parent.")
    if existing:
        write(output / "status.json", {"state": "25_to_50_rsi", "parent": ancestry,
                                      "comparison": "reuse existing one-shot 50% baselines"})
        evaluations = {method: existing / method / "s50/evaluation.json" for method in ("wanda", "sparsegpt")}
        for path in evaluations.values():
            if not path.is_file():
                raise ValueError(f"Archived baseline not found: {path}")
        next_selection = rsi(root, output / "g2-rsi", sparse, gate, 0.5, gpus[0])
    else:
        write(output / "status.json", {"state": "25_to_50_parallel", "parent": ancestry})
        evaluations = {}
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = {method: pool.submit(run_branch, root, output / f"g2-{method}", sparse, gate, 0.5, method, gpu)
                    for method, gpu in zip(("wanda", "sparsegpt"), gpus[1:], strict=True)}
            editor = pool.submit(rsi, root, output / "g2-rsi", sparse, gate, 0.5, gpus[0])
            next_selection = editor.result()
            for method, task in jobs.items():
                path, status = task.result()
                if status:
                    raise RuntimeError(f"{method} returned {status}; see {path.parents[1] / 'runtime.log'}.")
                evaluations[method] = path
    second_candidate, editor_eval, _ = winner(next_selection)
    evaluations["rsi"] = editor_eval

    compared = {name: read(path) for name, path in evaluations.items()}
    for name, report in compared.items():
        for field in ("checkpoint", "target_sparsity", "weights", "gate_sha256", "calibration_sha256", "settings"):
            if report[field] != compared["rsi"][field]:
                raise ValueError(f"{name} disagrees on {field}.")
        pruning = report["pruning"]
        if pruning["measured_zero_count"] * 2 != report["weights"]:
            raise ValueError(f"{name} used a different cumulative budget.")
        if name == "rsi" or not existing:
            if pruning["parent_mask_sha256"] != manifest["mask_sha256"] or pruning["newly_pruned"] != manifest["pruned"]:
                raise ValueError(f"{name} used a different parent or additional budget.")
    ours = compared["rsi"]
    scores = {name: {"ppl": r["wikitext2"]["ppl"], "mean_accuracy": r["mean_accuracy"],
                     "benchmarks": r["benchmarks"], "evaluation": str(evaluations[name])}
              for name, r in compared.items()}
    wins = {name: {"ppl": ours["wikitext2"]["ppl"] < r["wikitext2"]["ppl"],
                   "mean_accuracy": ours["mean_accuracy"] > r["mean_accuracy"]}
            for name, r in compared.items() if name != "rsi"}
    final = output / "comparison.json"
    write(final, {"schedule": [0, 0.25, 0.5], "g1_parent": ancestry,
                  "baseline_protocol": "archived_one_shot_50" if existing else "same_25_percent_parent",
                  "g2_rsi_candidate": second_candidate, "g2_rsi_selection": str(next_selection),
                  "g2_rsi_authored_by_editor": second_candidate != "c0", "scores": scores, "rsi_wins": wins})
    write(output / "status.json", {"state": "complete", "comparison": str(final)})
    print(final, flush=True)


if __name__ == "__main__":
    main()
