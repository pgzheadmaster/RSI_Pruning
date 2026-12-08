"""Run uniform Wanda through the unified 25%-to-50% policy execution path."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import torch

from diagnosis.importance_observed import _observations
from pruning.benchmark_data import sha256
from pruning.evaluation import _load_model
from pruning.live_compare import exact_budget, module_config
from pruning.live_programs import read_json, write_json
from pruning.packed import PackedParent
from pruning.policy_evaluation import evaluate_policy, proxy_metrics


WANDA_POLICY = """def score_weights(api, module):
    W = api.weight(module).float()
    X = api.structure(module)["input_l2"]
    return W.abs() * X.unsqueeze(0)


def allocate_sparsity(api, modules, target_sparsity):
    return {name: target_sparsity for name in modules}


def get_grouping(api, module):
    return "rowwise"
"""


def run(feedback, output, device):
    start = perf_counter()
    prior = read_json(feedback / "summary.json")
    comparison = read_json(prior["source"])
    parent = PackedParent(comparison["parent"]["manifest"], verify=True)
    reference = PackedParent(prior["results"]["reference"]["mask_manifest"], verify=True)
    observed = Path(comparison["source_observe"])
    info, rows = _observations(observed)
    modules = module_config(rows)
    if (parent.digest != prior["parent"]["mask_sha256"] or parent.digest != info["parent_mask_sha256"]
            or reference.digest != prior["results"]["reference"]["mask_sha256"]
            or parent.modules.keys() != modules.keys()):
        raise ValueError("The archived observations, masks and proxy evaluation do not share this experiment.")
    for name, module in modules.items():
        module["parent_pruned"] = parent.modules[name]["pruned"]
        module["parent_sparsity"] = module["parent_pruned"] / module["weight_count"]
    target = exact_budget(0.5, sum(module["weight_count"] for module in modules.values()))

    proxy_path = feedback / "proxy_input_ids.pt"
    if sha256(proxy_path) != prior["proxy"]["token_sha256"]:
        raise ValueError("The proxy token file differs from the archived measurement.")
    tokens = torch.load(proxy_path, map_location="cpu", weights_only=True)
    if tokens.shape != (prior["proxy"]["sequence_count"], prior["proxy"]["sequence_length"]):
        raise ValueError("Unexpected proxy token shape.")
    code = output / "policy.py"
    code.write_text(WANDA_POLICY, encoding="utf-8")
    config = {
        "policy": str(code), "observed": str(observed), "modules": modules,
        "target_pruned": target, "bounds": [0.4, 0.6],
        "context": {"target_sparsity": 0.5, "parent_sparsity": 0.25},
        "parent_mask_manifest": str(parent.path),
    }

    model, _ = _load_model(Path(info["checkpoint"]), device)
    parent.apply(model)
    parent_metrics, cache = proxy_metrics(model, tokens)
    prepared = perf_counter()
    print(f"Parent PPL={parent_metrics['ppl']:.8f}; starting fixed policy trial", flush=True)
    result = evaluate_policy(model, parent, tokens, cache, config, output)
    execution = result["execution"]
    old_scores = prior["results"]["reference"]
    matches = {
        "parent_proxy_ppl": math.isclose(parent_metrics["ppl"], prior["parent"]["proxy_ppl"], abs_tol=1e-4),
        "counts_per_module": execution["counts"] == {name: values["pruned"] for name, values in reference.modules.items()},
        "mask_hash": execution["mask_sha256"] == reference.digest,
        "proxy_ppl": math.isclose(result["scores"]["ppl"], old_scores["proxy_ppl"], abs_tol=1e-4),
        "proxy_kl": math.isclose(result["scores"]["relative_kl"], old_scores["relative_kl"], abs_tol=1e-6),
    }
    result.update(checks=matches, original_reference_mask_sha256=reference.digest, parent_scores=parent_metrics,
                  proxy_token_sha256=prior["proxy"]["token_sha256"], parent_preparation_seconds=prepared - start,
                  wall_seconds=perf_counter() - start)
    write_json(output / "summary.json", result)
    print(f"Wanda checks {matches}, trial {result['seconds']['total']:.1f}s", flush=True)
    if not all(matches.values()):
        raise RuntimeError("The unified policy execution differs from the archived Wanda reference.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feedback", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.feedback.resolve(), args.output.resolve(), args.device)
