"""Run fair matched-budget fixed-recovery baselines for 1-shot Wanda and 1-shot SparseGPT (50%, 60%, 70%).

Uses the EXACT same unlabeled C4 calibration data (512x512 Top-128 teacher targets), exact same
SRAdafactor optimizer, exact same step budget (32 steps x grad_accum=4 = 131K tokens), bit-exact
zero-mask lock, and unified Gate evaluation as SelfWrite-RSI.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from time import perf_counter

import torch

from pruning.baselines import prune_baseline
from pruning.evaluation import _load_model
from pruning.gate_metrics import GateMetrics
from pruning.live_programs import read_json, write_json
from pruning.masked_recovery import (
    default_ce_loss,
    default_kl_loss,
    default_recovery_config,
    default_select_targets,
    prepare_recovery_cache,
    run_masked_recovery,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("wanda", "sparsegpt"), required=True)
    parser.add_argument("--loss-mode", choices=("ce", "kl"), default="ce")
    parser.add_argument("--sparsities", type=float, nargs="+", default=[0.5, 0.6, 0.7])
    parser.add_argument("--observed", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument("--num-seqs", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--total-steps", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    obs_report = read_json(args.observed / "observe_report.json")
    checkpoint = Path(obs_report["checkpoint"]).resolve(strict=True)
    cal_ids = torch.load(args.observed / "calibration_input_ids.pt", map_location="cpu", weights_only=True)
    norms = torch.load(args.observed / "activation_channel_l2.pt", map_location="cpu", weights_only=True)
    module_names = list(norms.keys())

    torch.set_num_threads(4)
    torch.cuda.set_device(args.device)

    print(f"Loading dense parent to cache {args.num_seqs}x{args.seq_len} Top-128 teacher targets on {args.device}...", flush=True)
    base_model, _ = _load_model(checkpoint, args.device)
    cache = prepare_recovery_cache(base_model, cal_ids, num_seqs=args.num_seqs, seq_len=args.seq_len, batch_size=4)
    del base_model
    torch.cuda.empty_cache()

    summary = {}
    for rate in args.sparsities:
        tag_mid = "stdsft" if args.loss_mode == "ce" else "fixedrec"
        tag = f"{args.method}_{tag_mid}_s{int(round(rate * 100))}"
        t0 = perf_counter()
        print(f"\n=== Running {tag} on {args.device} (steps={args.total_steps}, ga={args.grad_accum}) ===", flush=True)
        model, tokenizer = _load_model(checkpoint, args.device)
        modules = {name: model.get_submodule(name) for name in module_names}
        prune_info = prune_baseline(model, cal_ids, modules, rate, args.method, batch_size=2)
        t_prune = perf_counter() - t0
        print(
            f"{tag}: pruned {prune_info['actual_pruned']}/{prune_info['total_weights']} "
            f"({prune_info['sparsity']:.6f}) in {t_prune:.1f}s",
            flush=True,
        )

        keep_masks = {name: (model.get_submodule(name).weight.data != 0).to("cpu") for name in module_names}

        torch.cuda.reset_peak_memory_stats(args.device)
        rec_info = run_masked_recovery(
            model,
            keep_masks,
            cache,
            select_fn=default_select_targets,
            loss_fn=(default_ce_loss if args.loss_mode == "ce" else default_kl_loss),
            config_fn=default_recovery_config,
            total_steps=args.total_steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
        )
        peak_gb = torch.cuda.max_memory_allocated(args.device) / 1024**3
        print(
            f"{tag}: recovery done in {rec_info['recovery_seconds']:.1f}s | "
            f"loss {rec_info['loss_start']} -> {rec_info['loss_end']} | "
            f"verified_sparsity={rec_info['verified_sparsity']:.6f} (peak VRAM={peak_gb:.1f} GB)",
            flush=True,
        )

        scorer = GateMetrics(
            model, tokenizer, args.gate,
            ppl_tokens=32768, questions_per_task=256, context_length=512, batch_size=4,
        )
        gate_metrics = scorer.score()
        result = {
            "method": f"{args.method}+" + ("standard_sft_ce" if args.loss_mode == "ce" else "fixed_kl"),
            "target_sparsity": rate,
            "prune_info": prune_info,
            "recovery_info": rec_info,
            "prune_seconds": round(t_prune, 2),
            "total_seconds": round(perf_counter() - t0, 2),
            **gate_metrics,
        }
        write_json(out / f"{tag}.json", result)
        b_pct = {k: round(v["accuracy"] * 100, 2) for k, v in gate_metrics["benchmarks"].items()}
        print(
            f"{tag} GATE DONE: WikiText2 PPL={gate_metrics['wikitext2']['ppl']:.4f}, "
            f"Mean Acc={gate_metrics['mean_accuracy']*100:.2f}%, {b_pct}",
            flush=True,
        )
        summary[tag] = {
            "wikitext2_ppl": gate_metrics["wikitext2"]["ppl"],
            "mean_accuracy": gate_metrics["mean_accuracy"],
            "benchmarks": b_pct,
            "verified_sparsity": rec_info["verified_sparsity"],
            "recovery_seconds": rec_info["recovery_seconds"],
        }
        del scorer, model, keep_masks
        gc.collect()
        torch.cuda.empty_cache()

    sum_tag = "stdsft" if args.loss_mode == "ce" else "fixedrec"
    write_json(out / f"{args.method}_{sum_tag}_summary.json", summary)
    print(f"\nALL {args.method.upper()}+FIXED_RECOVERY RUNS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
