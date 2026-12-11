"""Run 2024-2025 modern unstructured pruning baselines on Ornith-1.5-9B under the exact Unified Gate & 64-step budget.

Baselines covered at 50%, 60%, 70% exact global unstructured sparsity:
  1. OWL (ICML 2024, Outlier Weighed Layerwise Sparsity): 1-shot + 64-step Standard SFT (CE)
  2. AutoPrune-SDSA (arXiv:2511.15390, Skew-Aware Dynamic Sparsity Allocation): 1-shot + 64-step Standard SFT (CE)
  3. Wanda + RigL / SEFT (Dynamic Sparse Recovery, 64-step Standard SFT (CE) with |grad| grow / |W| drop)

All runs use:
  - Unified Gate: 32,768 WikiText2 tokens + 256 items x 4 tasks (MMLU, PIQA, ARC-C, HellaSwag)
  - Exact matched recovery budget: 64 steps x bs=4 x ga=2 = 262,144 C4 tokens (1 epoch), zero QA leakage
  - Bit-exact zero-mask verification (`W[~mask] == 0`, exact target_pruned count)
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from time import perf_counter

import torch

from pruning.allocation import _validate_counts
from pruning.bounded_allocation import project_target_sparsities
from pruning.evaluation import _load_model
from pruning.gate_metrics import GateMetrics
from pruning.live_programs import _proportional_counts, read_json, write_json
from pruning.masked_recovery import (
    default_ce_loss,
    default_recovery_config,
    default_select_targets,
    prepare_recovery_cache,
    run_masked_recovery,
)
from pruning.policy_execution import _slab_mask_fast


REPO = Path("/home/ljx/RSI_Prune")
OBS25 = REPO / "outputs/ornith-recursive-25-50-20261205-202752/observe-25"
REF50 = REPO / "outputs/ornith-unified-wanda-20261207-164908"
GATE_DIR = Path("/home/ljx/data/benchmark/gate")


def _compute_owl_proposals(model, modules_cfg: dict, in_norms: dict, target_sparsity: float, bounds: list[float], lam: float = 0.08, m_thresh: float = 5.0) -> dict[str, float]:
    """OWL (ICML 2024): layerwise sparsity inversely proportional to Wanda outlier ratio (A_ij > M * mean(A))."""
    ratios = {}
    with torch.inference_mode():
        for m in modules_cfg:
            w = model.get_submodule(m).weight.detach().float()
            in_l2 = in_norms[m].to(device=w.device, dtype=torch.float32).unsqueeze(0)
            metric = w.abs() * in_l2
            mean_val = metric.mean().clamp_min(1e-12)
            ratios[m] = float((metric > (m_thresh * mean_val)).float().mean().item())
    lo_r, hi_r = min(ratios.values()), max(ratios.values())
    span = max(hi_r - lo_r, 1e-12)
    mean_r = sum(ratios.values()) / len(ratios)
    # Higher outlier ratio -> LOWER sparsity (more protection)
    return {
        m: min(bounds[1], max(bounds[0], target_sparsity - lam * (ratios[m] - mean_r) / (0.5 * span)))
        for m in modules_cfg
    }


def _compute_sdsa_proposals(model, modules_cfg: dict, target_sparsity: float, bounds: list[float], lam: float = 0.08) -> dict[str, float]:
    """AutoPrune-SDSA (arXiv:2511.15390): layerwise sparsity inversely proportional to |W| statistical skewness."""
    skews = {}
    with torch.inference_mode():
        for m in modules_cfg:
            wa = model.get_submodule(m).weight.detach().float().abs()
            mu = wa.mean()
            diff = wa - mu
            std = diff.square().mean().sqrt().clamp_min(1e-12)
            skews[m] = float((diff.pow(3).mean() / std.pow(3)).item())
    lo_s, hi_s = min(skews.values()), max(skews.values())
    span = max(hi_s - lo_s, 1e-12)
    mean_s = sum(skews.values()) / len(skews)
    # Higher weight skewness (heavier outlier tail) -> LOWER sparsity (more protection)
    return {
        m: min(bounds[1], max(bounds[0], target_sparsity - lam * (skews[m] - mean_s) / (0.5 * span)))
        for m in modules_cfg
    }


def _apply_wanda_with_proposals(model, modules_cfg: dict, in_norms: dict, proposals: dict[str, float], target_sparsity: float, bounds: list[float]) -> tuple[dict[str, torch.Tensor], list[float]]:
    module_names = list(modules_cfg.keys())
    total_w = sum(modules_cfg[m]["weight_count"] for m in module_names)
    target_pruned = int(round(total_w * target_sparsity))
    cfg_dense = {m: {**modules_cfg[m], "parent_pruned": 0} for m in module_names}
    counts, _ = project_target_sparsities(proposals, cfg_dense, target_pruned, bounds)
    _validate_counts(counts, cfg_dense, target_pruned)

    keep_masks = {}
    tot_p = 0
    with torch.inference_mode():
        for m in module_names:
            mod = model.get_submodule(m)
            w = mod.weight.data
            rows, cols = w.shape
            pmask = torch.ones((rows, cols), device=w.device, dtype=torch.bool)
            in_l2 = in_norms[m].to(device=w.device, dtype=torch.float32).unsqueeze(0)
            scores = w.float().abs() * in_l2
            budgets = _proportional_counts([cols] * rows, int(counts[m]))
            km = _slab_mask_fast(scores, "rowwise", budgets, pmask)
            w.mul_(km)
            keep_masks[m] = km.to("cpu")
            tot_p += int(km.numel() - km.sum().item())
    assert tot_p == target_pruned, f"Exact sparsity mismatch: {tot_p} != {target_pruned}"
    rates = [counts[m] / modules_cfg[m]["weight_count"] for m in module_names]
    return keep_masks, [round(min(rates), 4), round(max(rates), 4)]


def _eval_gate(model, tok) -> dict:
    scorer = GateMetrics(model, tok, GATE_DIR, ppl_tokens=32768, questions_per_task=256, context_length=512, batch_size=4)
    gm = scorer.score()
    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    return gm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--total-steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "modern_baselines_results.json"

    obs = read_json(OBS25 / "observe_report.json")
    cfg50 = read_json(REF50 / "execution_input.json")
    modules_cfg = cfg50["modules"]
    module_names = list(modules_cfg.keys())
    ckpt = Path(obs["checkpoint"]).resolve(strict=True)
    cal_ids = torch.load(OBS25 / "calibration_input_ids.pt", map_location="cpu", weights_only=True)
    norms_raw = torch.load(OBS25 / "activation_channel_l2.pt", map_location="cpu", weights_only=True)
    in_norms = {m: norms_raw[m]["input"] for m in module_names}

    torch.set_num_threads(4)
    torch.cuda.set_device(args.device)
    print(f"Loading dense {ckpt.name} on {args.device}...", flush=True)
    model, tok = _load_model(ckpt, args.device)

    # Backup dense weights & norms on CPU RAM for instant clean restoration between runs
    t0 = perf_counter()
    dense_weights = {m: model.get_submodule(m).weight.detach().to("cpu", copy=True) for m in module_names}
    dense_norms = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if "norm" in n.lower() and p.ndim == 1}
    print(f"Backed up dense weights + {len(dense_norms)} norms in {perf_counter()-t0:.1f}s", flush=True)

    # Build pure C4 512x512 cache (Standard SFT uses only labels, zero extra teacher leakage)
    c4_cache = prepare_recovery_cache(model, cal_ids, num_seqs=512, seq_len=512, top_k=128, batch_size=4)

    def restore_dense():
        with torch.no_grad():
            for m, t in dense_weights.items():
                model.get_submodule(m).weight.data.copy_(t)
            for n, t in dense_norms.items():
                model.get_parameter(n).data.copy_(t)

    # Pre-compute OWL and SDSA allocation proposals once on dense M0 for each sparsity level
    sparsities = [
        (0.50, [0.40, 0.60]),
        (0.60, [0.48, 0.72]),
        (0.70, [0.55, 0.85]),
    ]
    owl_props = {sp: _compute_owl_proposals(model, modules_cfg, in_norms, sp, bnd) for sp, bnd in sparsities}
    sdsa_props = {sp: _compute_sdsa_proposals(model, modules_cfg, sp, bnd) for sp, bnd in sparsities}
    unif_props = {sp: {m: sp for m in module_names} for sp, _ in sparsities}

    def rigl_sched(_api, _dr, _ts):
        return {
            4:  {"swap_frac": 0.025, "revive_alpha": 0.0},
            16: {"swap_frac": 0.015, "revive_alpha": 0.0},
            32: {"swap_frac": 0.010, "revive_alpha": 0.0},
        }

    def rigl_scores(_api, _mod, W, _Wp, grad, _mask, _pmask):
        return grad.abs(), W.abs()

    results = {}
    for sp, bounds in sparsities:
        sp_pct = int(round(sp * 100))

        # --- 1. OWL (ICML 2024): 1-shot + 64-step Standard SFT (CE) ---
        restore_dense()
        km, sp_rng = _apply_wanda_with_proposals(model, modules_cfg, in_norms, owl_props[sp], sp, bounds)
        gm_1shot = _eval_gate(model, tok)
        b1 = {k: round(v["accuracy"] * 100, 2) for k, v in gm_1shot["benchmarks"].items()}
        print(f">>> [OWL 1-shot s{sp_pct}] sp={sp_rng} | WT2={gm_1shot['wikitext2']['ppl']:.4f} | Mean={gm_1shot['mean_accuracy']*100:.2f}% {b1}", flush=True)
        results[f"owl_1shot_s{sp_pct}"] = {"sp_range": sp_rng, "gate": gm_1shot}

        rec_owl = run_masked_recovery(
            model, km, c4_cache,
            select_fn=default_select_targets, loss_fn=default_ce_loss, config_fn=default_recovery_config,
            total_steps=args.total_steps, batch_size=args.batch_size, grad_accum=args.grad_accum,
        )
        gm_rec = _eval_gate(model, tok)
        b2 = {k: round(v["accuracy"] * 100, 2) for k, v in gm_rec["benchmarks"].items()}
        print(f">>> [OWL + 64st SFT s{sp_pct}] ({rec_owl['recovery_seconds']}s) | WT2={gm_rec['wikitext2']['ppl']:.4f} | Mean={gm_rec['mean_accuracy']*100:.2f}% {b2}", flush=True)
        results[f"owl_sft64_s{sp_pct}"] = {"sp_range": sp_rng, "recovery": rec_owl, "gate": gm_rec}
        write_json(res_path, results)
        del km

        # --- 2. AutoPrune-SDSA (arXiv:2511.15390): 1-shot + 64-step Standard SFT (CE) ---
        restore_dense()
        km, sp_rng = _apply_wanda_with_proposals(model, modules_cfg, in_norms, sdsa_props[sp], sp, bounds)
        gm_1shot = _eval_gate(model, tok)
        b1 = {k: round(v["accuracy"] * 100, 2) for k, v in gm_1shot["benchmarks"].items()}
        print(f">>> [AutoPrune-SDSA 1-shot s{sp_pct}] sp={sp_rng} | WT2={gm_1shot['wikitext2']['ppl']:.4f} | Mean={gm_1shot['mean_accuracy']*100:.2f}% {b1}", flush=True)
        results[f"sdsa_1shot_s{sp_pct}"] = {"sp_range": sp_rng, "gate": gm_1shot}

        rec_sdsa = run_masked_recovery(
            model, km, c4_cache,
            select_fn=default_select_targets, loss_fn=default_ce_loss, config_fn=default_recovery_config,
            total_steps=args.total_steps, batch_size=args.batch_size, grad_accum=args.grad_accum,
        )
        gm_rec = _eval_gate(model, tok)
        b2 = {k: round(v["accuracy"] * 100, 2) for k, v in gm_rec["benchmarks"].items()}
        print(f">>> [AutoPrune-SDSA + 64st SFT s{sp_pct}] ({rec_sdsa['recovery_seconds']}s) | WT2={gm_rec['wikitext2']['ppl']:.4f} | Mean={gm_rec['mean_accuracy']*100:.2f}% {b2}", flush=True)
        results[f"sdsa_sft64_s{sp_pct}"] = {"sp_range": sp_rng, "recovery": rec_sdsa, "gate": gm_rec}
        write_json(res_path, results)
        del km

        # --- 3. Wanda + RigL / SEFT (Dynamic Sparse Recovery, 64-step Standard SFT CE) ---
        restore_dense()
        km, sp_rng = _apply_wanda_with_proposals(model, modules_cfg, in_norms, unif_props[sp], sp, bounds)
        rec_rigl = run_masked_recovery(
            model, km, c4_cache,
            select_fn=default_select_targets, loss_fn=default_ce_loss, config_fn=default_recovery_config,
            rewire_schedule_fn=rigl_sched, rewire_scores_fn=rigl_scores,
            parent_weights=dense_weights,
            total_steps=args.total_steps, batch_size=args.batch_size, grad_accum=args.grad_accum,
        )
        gm_rec = _eval_gate(model, tok)
        b2 = {k: round(v["accuracy"] * 100, 2) for k, v in gm_rec["benchmarks"].items()}
        print(f">>> [Wanda + RigL 64st SFT s{sp_pct}] ({rec_rigl['recovery_seconds']}s, flips={rec_rigl['net_mask_flip_pct']}%) | WT2={gm_rec['wikitext2']['ppl']:.4f} | Mean={gm_rec['mean_accuracy']*100:.2f}% {b2}", flush=True)
        results[f"wanda_rigl_sft64_s{sp_pct}"] = {"sp_range": sp_rng, "recovery": rec_rigl, "gate": gm_rec}
        write_json(res_path, results)
        del km

    print("\n=== ALL 2024-2025 MODERN BASELINES COMPLETED! ===", flush=True)


if __name__ == "__main__":
    main()
