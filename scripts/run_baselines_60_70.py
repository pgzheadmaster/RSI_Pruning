"""Run 1-shot Wanda or SparseGPT baselines at requested sparsities and evaluate on the shared Gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from pruning.baselines import prune_baseline
from pruning.evaluation import _load_model
from pruning.gate_metrics import GateMetrics
from pruning.live_programs import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("wanda", "sparsegpt"), required=True)
    parser.add_argument("--sparsities", type=float, nargs="+", default=[0.6, 0.7])
    parser.add_argument("--observed", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    obs_report = read_json(args.observed / "observe_report.json")
    checkpoint = Path(obs_report["checkpoint"]).resolve(strict=True)
    cal_ids = torch.load(args.observed / "calibration_input_ids.pt", map_location="cpu", weights_only=True)
    norms = torch.load(args.observed / "activation_channel_l2.pt", map_location="cpu", weights_only=True)
    module_names = list(norms.keys())

    torch.cuda.set_device(args.device)
    summary = {}
    for rate in args.sparsities:
        tag = f"{args.method}_s{int(round(rate * 100))}"
        t0 = perf_counter()
        print(f"=== Running {tag} on {args.device} (cal={tuple(cal_ids.shape)}) ===", flush=True)
        model, tokenizer = _load_model(checkpoint, args.device)
        modules = {name: model.get_submodule(name) for name in module_names}
        prune_info = prune_baseline(model, cal_ids, modules, rate, args.method, batch_size=2)
        t_prune = perf_counter() - t0
        print(f"{tag}: pruned {prune_info['actual_pruned']}/{prune_info['total_weights']} ({prune_info['sparsity']:.6f}) in {t_prune:.1f}s", flush=True)

        scorer = GateMetrics(
            model, tokenizer, args.gate,
            ppl_tokens=32768, questions_per_task=256, context_length=512, batch_size=4,
        )
        metrics = scorer.score()
        rec = {
            "method": args.method,
            "target_sparsity": rate,
            "prune_info": prune_info,
            "prune_seconds": round(t_prune, 2),
            "total_seconds": round(perf_counter() - t0, 2),
            **metrics,
        }
        write_json(out / f"{tag}.json", rec)
        summary[tag] = {
            "wikitext2_ppl": metrics["wikitext2"]["ppl"],
            "mean_accuracy": metrics["mean_accuracy"],
            "benchmarks": {k: v["accuracy"] for k, v in metrics["benchmarks"].items()},
            "total_seconds": rec["total_seconds"],
        }
        print(f"{tag} DONE: WikiText2 PPL={metrics['wikitext2']['ppl']:.4f}, Mean Acc={metrics['mean_accuracy']*100:.2f}%", flush=True)
        del model, tokenizer, modules, scorer
        torch.cuda.empty_cache()

    write_json(out / f"{args.method}_summary.json", summary)
    print(f"ALL DONE for {args.method}:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
