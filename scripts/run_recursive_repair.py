"""Run the repaired second generation and two fixed controls from one 25% parent."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import shutil

from run_recursive_25_50 import execute, locked, read, selection, write


def _start(root, output, source, archive, gate, gpus):
    parent = read(source / "parent-selection.json")
    observe = source / "observe-25"
    observation = read(observe / "observe_report.json")
    manifest = read(Path(parent["manifest"]))
    weights = sum(item["shape"][0] * item["shape"][1] for item in manifest["modules"].values())
    if (
        observation["parent_mask_sha256"] != parent["mask_sha256"]
        or Path(observation["parent_mask_manifest"]).resolve() != Path(parent["manifest"]).resolve()
        or manifest["pruned"] * 4 != weights
    ):
        raise ValueError("The archived Observe and selected 25% parent do not match.")
    previous_d1 = source / "g2-rsi/d1/importance.py"
    baselines = {name: archive / name / "s50/evaluation.json" for name in ("wanda", "sparsegpt")}
    for path in (previous_d1, *baselines.values(), gate / "manifest.json"):
        if not path.is_file():
            raise FileNotFoundError(path)
    path_bytes = sum(item["bytes"] for item in manifest["modules"].values())
    if shutil.disk_usage(output).free < 5 * path_bytes + 800 * 1024**2:
        raise RuntimeError("Insufficient disk space for the five packed masks and bounded worker files.")

    initial = {"parent": parent, "source_observe": str(observe), "baseline_protocol": "archived_one_shot_50",
               "schedule": [0, 0.25, 0.5], "gpus": gpus, "started_utc": datetime.now(timezone.utc).isoformat()}
    status = {"state": "running", **initial, "branches": dict.fromkeys(gpus, "running")}
    write(output / "status.json", status)

    def branch(name):
        target = output / name
        target.mkdir()
        command = ["pruning.live_compare", "--method", name, "--observed", observe,
                   "--gate", gate, "--output", target, "--rates", "0.5"]
        if name == "rsi":
            command.extend(("--p2-candidates", "--recursive-repair"))
        if name == "old_d1":
            command.extend(("--fixed-importance", previous_d1))
        return execute(command, gpus[name], target / "runtime.log", root)

    failures = {}
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        jobs = {pool.submit(branch, name): name for name in gpus}
        for job in as_completed(jobs):
            name = jobs[job]
            try:
                code = job.result()
            except Exception as error:
                failures[name] = str(error)
            else:
                if code:
                    failures[name] = f"Exit {code}; see {output / name / 'runtime.log'}"
            status["branches"][name] = "failed" if name in failures else "complete"
            write(output / "status.json", status)

    paths = dict(baselines)
    for name in ("reference", "old_d1"):
        path = output / name / "s50" / name / "evaluation.json"
        if name not in failures:
            paths[name] = path
    selected = selection(output / "rsi", 0.5)
    rsi = read(selected) if "rsi" not in failures else None
    if rsi:
        paths.update({name: Path(item["evaluation"]) for name, item in rsi["candidates"].items()})
    reports = {name: read(path) for name, path in paths.items()}
    anchor = reports.get("reference", reports["wanda"])
    scores = {}
    for name, report in reports.items():
        for key in ("checkpoint", "target_sparsity", "weights", "gate_sha256", "calibration_sha256", "settings"):
            if report[key] != anchor[key]:
                raise ValueError(f"{name} and the comparison protocol disagree on {key}.")
        pruning = report["pruning"]
        if pruning["measured_zero_count"] * 2 != weights:
            raise ValueError(f"{name} is not exactly 50% sparse.")
        if name not in baselines and (pruning["parent_mask_sha256"] != parent["mask_sha256"]
                                      or pruning["newly_pruned"] != manifest["pruned"]):
            raise ValueError(f"{name} used another parent or additional budget.")
        scores[name] = {"ppl": report["wikitext2"]["ppl"], "mean_accuracy": report["mean_accuracy"],
                        "benchmarks": report["benchmarks"], "evaluation": str(paths[name]),
                        "mask_sha256": pruning.get("mask_sha256")}

    candidates = [name for name in ("reference", "c0", "c1", "c2") if name in scores]
    ranking = sorted(candidates, key=lambda name: (scores[name]["ppl"], -scores[name]["mean_accuracy"], name))
    winner = ranking[0] if ranking else None
    if "reference" in scores and winner and scores[winner]["mask_sha256"] == scores["reference"]["mask_sha256"]:
        winner = "reference"
    best_rsi = rsi["winner"] if rsi else None
    comparisons = ({name: {"ppl": scores[best_rsi]["ppl"] < scores[name]["ppl"],
                           "mean_accuracy": scores[best_rsi]["mean_accuracy"] > scores[name]["mean_accuracy"]}
                    for name in (*baselines, "reference") if name in scores} if best_rsi else {})
    result = {**initial, "scores": scores, "failures": failures, "best_rsi": best_rsi,
              "selection": {"winner": winner, "ranking_by_ppl": ranking, "autonomous_win": winner in ("c0", "c1", "c2")},
              "rsi_wins": comparisons, "rsi_selection": str(selected) if rsi else None}
    final = output / "comparison.json"
    write(final, result)
    write(output / "status.json", {**status, "state": "partial" if failures else "complete", "comparison": str(final)})
    print(final, flush=True)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous-run", type=Path, required=True)
    parser.add_argument("--existing-baselines", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--gpus", nargs=3, required=True, metavar=("RSI", "REFERENCE", "OLD_D1"))
    args = parser.parse_args()
    if len(set(args.gpus)) != 3 or not all(gpu.isdecimal() for gpu in args.gpus):
        parser.error("Use three different GPU IDs.")
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve(strict=True)
    with locked(output / ".supervisor.lock"):
        if (output / "status.json").exists():
            parser.error("Use a fresh output directory to preserve the prior experiment and logs.")
        try:
            return _start(root, output, args.previous_run.resolve(strict=True), args.existing_baselines.resolve(strict=True),
                          args.gate.resolve(strict=True), dict(zip(("rsi", "reference", "old_d1"), args.gpus, strict=True)))
        except Exception as error:
            write(output / "status.json", {"state": "failed", "error": str(error)})
            raise


if __name__ == "__main__":
    raise SystemExit(main())
