"""Validate a D2 damage estimator on Linears held out from the editor."""

from collections import defaultdict
from itertools import combinations
from math import isclose
from statistics import correlation

from .live_programs import read_json, write_json


PROBE_TOOL = "probe_unstructured_damage"
ERROR = "relative_squared_output_error"
SCORE_SCALE = 100.0
MIN_SPEARMAN = 0.4
SCALE_REL_TOL = 0.05
SCALE_ABS_TOL = 1e-6
HOLDOUT_SIZE = 5
SEVERE_D1_RATIO = 2.0
SEVERE_D1_GAP = 0.05


def _ranks(values):
    ranks = [0.0] * len(values)
    sorted_ids = sorted(range(len(values)), key=values.__getitem__)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[sorted_ids[stop]] == values[sorted_ids[start]]:
            stop += 1
        for i in sorted_ids[start:stop]:
            ranks[i] = (start + stop + 1) / 2
        start = stop
    return ranks


def spearman(predicted, measured):
    if len(predicted) < 2 or len(set(predicted)) < 2 or len(set(measured)) < 2:
        return None
    return correlation(_ranks(predicted), _ranks(measured))


def holdout_modules(modules, excluded):
    depth_count = max(info["block_index"] for info in modules.values()) + 1
    bands = defaultdict(list)
    for name, info in modules.items():
        if name not in excluded and info["weight_count"] > info["parent_pruned"]:
            bands[info["block_index"] * HOLDOUT_SIZE // depth_count].append(name)
    selected, projections = [], set()
    for band, names in sorted(bands.items()):
        center = (band + 0.5) * depth_count / HOLDOUT_SIZE - 0.5
        key = lambda name: (tuple(name.split(".")[-2:]) in projections,
                            abs(modules[name]["block_index"] - center), name)
        choice = min(names, key=key)
        selected.append(choice)
        projections.add(tuple(choice.split(".")[-2:]))
    if len(selected) < HOLDOUT_SIZE:
        available = set().union(*bands.values()) - set(selected)
        selected.extend(sorted(available)[:HOLDOUT_SIZE - len(selected)])
    if len(selected) < 4:
        raise ValueError("Fewer than four unobserved modules are available for the D2 audit.")
    return selected


def explored_modules(evidence):
    return {item["arguments"]["module"] for item in evidence if "module" in item["arguments"]}


def audit_submission(folder, spec, proposal, probe, run_worker, excluded):
    """Use fresh modules for every effectiveness check, including after a revision."""
    path = folder / "audit.json"
    if path.is_file():
        cached = read_json(path)
        if cached["program_sha256"] != proposal["program_sha256"]:
            raise ValueError("Cached D2 audit belongs to a different program.")
        return cached
    heldout = holdout_modules(spec["modules"], excluded | explored_modules(proposal["evidence"]))
    print("D2 auditing", len(heldout), "held-out modules", flush=True)
    measurements = {name: probe.audit_module(name, SCORE_SCALE) for name in heldout}
    comparable = [name for name in heldout if measurements[name]["scaled_d1_mask_matches"]]
    scale_error = None
    scaled = {}
    if comparable:
        scaled_output = folder / "scaled"
        scaled_output.mkdir(exist_ok=True)
        try:
            result = run_worker("d2", {**spec, "program": proposal["program"],
                                       "d2_audit_modules": comparable, "d2_score_multiplier": SCORE_SCALE},
                                scaled_output, 300)
            scaled = result["scores"]
        except ValueError as error:
            scale_error = str(error)
    predictions = proposal["scores"]
    actual = {name: measurements[name]["methods"]["d1"][ERROR] for name in heldout}
    reference = {name: measurements[name]["methods"]["wanda"][ERROR] for name in heldout}
    rho = spearman([predictions[name] for name in heldout], list(actual.values()))
    reversed_pairs, aligned = [], 0
    for a, b in combinations(heldout, 2):
        low, high = sorted((a, b), key=actual.__getitem__)
        if actual[high] < 1.5 * actual[low] or actual[high] - actual[low] < 1e-6:
            continue
        if predictions[high] < predictions[low]:
            reversed_pairs.append({"low_measured": low, "high_measured": high})
        elif predictions[high] > predictions[low]:
            aligned += 1
    unstable = [name for name in scaled if not isclose(predictions[name], scaled[name],
                                                       rel_tol=SCALE_REL_TOL, abs_tol=SCALE_ABS_TOL)]
    severe = [name for name in heldout if actual[name] >= SEVERE_D1_RATIO * reference[name]
              and actual[name] - reference[name] >= SEVERE_D1_GAP]
    failures = []
    if rho is None or rho < MIN_SPEARMAN:
        failures.append("low_or_undefined_rank_correlation")
    if reversed_pairs and len(reversed_pairs) > aligned:
        failures.append("reversed_majority_of_clear_pairs")
    if len(comparable) < 4 or scale_error or unstable:
        failures.append("score_scale_test_insufficient_or_unstable")
    report = {
        "program_sha256": proposal["program_sha256"],
        "mask_policy": "rowwise_on_remaining_weights", "additional_rate": probe.default_rate,
        "heldout_modules": heldout, "exploration_modules": sorted(explored_modules(proposal["evidence"])),
        "predictions": {name: predictions[name] for name in heldout},
        "measurements": measurements, "spearman": rho, "reversed_clear_pairs": reversed_pairs,
        "aligned_clear_pairs": aligned, "predictions_after_scoring_scale": scaled, "unstable_modules": unstable,
        "scale_execution_error": scale_error, "severe_d1_modules": severe,
        "passed": not failures, "failures": failures, "recommend_d1_revision": len(severe) >= 2,
        "thresholds": {"min_spearman": MIN_SPEARMAN, "d1_score_multiplier": SCORE_SCALE,
                       "scale_relative_tolerance": SCALE_REL_TOL, "scale_absolute_tolerance": SCALE_ABS_TOL,
                       "match_mask_for_scaling": True, "severe_d1_ratio_vs_wanda": SEVERE_D1_RATIO,
                       "severe_d1_relative_squared_error_gap": SEVERE_D1_GAP, "severe_d1_min_modules": 2},
    }
    write_json(path, report)
    print("D2 audit", "passed" if report["passed"] else "failed", "Spearman", rho,
          "scale failures", len(unstable), "D1 damage flags", len(severe), flush=True)
    return report


def revision_feedback(audit):
    modules = []
    for name in audit["heldout_modules"]:
        metrics = audit["measurements"][name]["methods"]
        modules.append({"module": name, "prediction": audit["predictions"][name],
                        "measured_relative_squared_error": metrics["d1"][ERROR],
                        "wanda_relative_squared_error": metrics["wanda"][ERROR],
                        "prediction_after_100x": audit["predictions_after_scoring_scale"].get(name)})
    return {"spearman": audit["spearman"], "failures": audit["failures"], "heldout_modules": modules,
            "reversed_clear_pairs": audit["reversed_clear_pairs"][:3],
            "severe_d1_modules": audit["severe_d1_modules"]}


def sensitivity_records(proposal, audit, rate):
    direct = {name: data["methods"]["d1"] for name, data in audit["measurements"].items()}
    observations = {item["result"]["module"]: item["result"]["methods"]["d1"]
                    for item in proposal["evidence"] if item["tool"] == PROBE_TOOL}
    records = {}
    for name, sensitivity in proposal["scores"].items():
        measured = direct.get(name) or observations.get(name)
        records[name] = {"sensitivity": sensitivity,
                         "tail_risk": ({key: measured[key] for key in ("channel_relative_error_p95", "channel_relative_error_p99")}
                                       if measured is not None else None),
                         "confidence": {"source": "holdout" if name in direct else
                                        ("exploration" if measured is not None else "model_prediction"),
                                        "holdout_spearman": audit["spearman"]},
                         "validity_range": [rate, rate]}
    return records
