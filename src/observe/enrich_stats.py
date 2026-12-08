"""Precompute rich white-box module & channel statistics for an observed parent."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from pruning.evaluation import _load_model
from pruning.packed import PackedParent


def _parse_module_meta(name: str) -> tuple[str, str]:
    parts = name.split(".")
    component = parts[-1]
    if "linear_attn" in parts:
        family = "linear_attn"
    elif "self_attn" in parts:
        family = "self_attn"
    elif "mlp" in parts:
        family = "mlp"
    else:
        family = parts[-2] if len(parts) >= 2 else "other"
    return family, component


def _rowwise_wanda_50_mask(weight: torch.Tensor, input_l2: torch.Tensor, parent_keep: torch.Tensor | None, target_sparsity: float = 0.5) -> torch.Tensor:
    """Fast GPU rowwise Wanda mask to target cumulative sparsity for local sensitivity probe."""
    rows, cols = weight.shape
    target_pruned = round(weight.numel() * float(target_sparsity))
    scores = weight.float().abs() * input_l2.to(device=weight.device, dtype=torch.float32).unsqueeze(0)
    if parent_keep is not None:
        live = parent_keep.to(device=weight.device)
        parent_pruned_per_row = (~live).sum(dim=1)
        live_per_row = live.sum(dim=1)
        additional = target_pruned - int(parent_pruned_per_row.sum().item())
        if additional <= 0:
            return live
        total_live = int(live_per_row.sum().item())
        add_per_row = torch.floor(live_per_row.float() * (additional / max(1, total_live))).long()
        rem = additional - int(add_per_row.sum().item())
        if rem > 0:
            add_per_row[:rem] += 1
        budgets = parent_pruned_per_row + add_per_row
        scores = scores.masked_fill(~live, -torch.inf)
    else:
        budgets = torch.full((rows,), cols // 2, device=weight.device, dtype=torch.long)

    keep = torch.ones_like(weight, dtype=torch.bool)
    if (budgets == budgets[0]).all().item():
        b = int(budgets[0].item())
        if 0 < b < cols:
            thresh = torch.kthvalue(scores, b, dim=1, keepdim=True).values
            below = scores < thresh
            tied = scores == thresh
            prune_ties = b - below.sum(dim=1, keepdim=True)
            keep = ~(below | (tied & (tied.cumsum(1) <= prune_ties)))
        elif b >= cols:
            keep.fill_(False)
    else:
        order = torch.argsort(scores, dim=1, stable=True)
        ranks = torch.arange(cols, device=weight.device)[None, :]
        keep.scatter_(1, order, ranks >= budgets[:, None])
    return keep


@torch.inference_mode()
def enrich(observed_dir: Path, *, device: str = "cuda:0", probe_windows: int = 16, probe_seq_len: int = 512, target_sparsity: float = 0.5) -> Path:
    start = perf_counter()
    observed_dir = observed_dir.resolve(strict=True)
    report = json.loads((observed_dir / "observe_report.json").read_text(encoding="utf-8"))
    checkpoint = Path(report["checkpoint"]).resolve(strict=True)
    norms = torch.load(observed_dir / "activation_channel_l2.pt", map_location="cpu", weights_only=True)
    cal_ids = torch.load(observed_dir / "calibration_input_ids.pt", map_location="cpu", weights_only=True)
    parent = PackedParent(report["parent_mask_manifest"], verify=True) if report.get("parent_mask_manifest") else None

    torch.cuda.set_device(device)
    model, _ = _load_model(checkpoint, device)
    if parent is not None:
        parent.apply(model)

    module_names = list(norms.keys())
    modules = {name: model.get_submodule(name) for name in module_names}

    # Precompute Wanda-50 local probe masks (just keep boolean masks on GPU one-by-one inside hooks?
    # Better: compute static weight+norm stats first, and during forward pass compute channel stats + local recon error!)
    probe_ids = cal_ids[:probe_windows, :probe_seq_len].contiguous()
    acc = {}
    wanda_masks = {}
    for name, mod in modules.items():
        w = mod.weight.detach()
        pkeep = parent.keep(name).to(device=w.device) if parent is not None else None
        in_l2 = norms[name]["input"].to(device=w.device, dtype=torch.float32)
        out_l2 = norms[name]["output"].to(device=w.device, dtype=torch.float32)
        wanda_masks[name] = _rowwise_wanda_50_mask(w, in_l2, pkeep, target_sparsity=target_sparsity).cpu()

        w_abs = w.float().abs()
        live_mask = pkeep if pkeep is not None else torch.ones_like(w, dtype=torch.bool)
        live_count = int(live_mask.sum().item())
        w_live = w_abs[live_mask]
        wanda_scores = w_abs * in_l2.unsqueeze(0)
        ws_live = wanda_scores[live_mask]
        ws_mean = float(ws_live.mean().item()) if live_count > 0 else 0.0
        out_5x = float((ws_live > 5.0 * ws_mean).float().mean().item()) if ws_mean > 0 else 0.0
        out_10x = float((ws_live > 10.0 * ws_mean).float().mean().item()) if ws_mean > 0 else 0.0
        family, comp = _parse_module_meta(name)
        in_mean = float(in_l2.mean().item())
        out_mean = float(out_l2.mean().item())
        acc[name] = {
            "module_family": family,
            "component": comp,
            "input_cv": float(in_l2.std(correction=0).item() / max(in_mean, 1e-8)),
            "output_cv": float(out_l2.std(correction=0).item() / max(out_mean, 1e-8)),
            "wanda_outlier_ratio_5x": out_5x,
            "wanda_outlier_ratio_10x": out_10x,
            "weight_abs_mean": float(w_live.mean().item()) if live_count > 0 else 0.0,
            "weight_std": float(w.float()[live_mask].std(correction=0).item()) if live_count > 1 else 0.0,
            "weight_row_l1": w_abs.sum(dim=1).cpu(),
            "weight_col_l1": w_abs.sum(dim=0).cpu(),
            # Running accumulators for forward pass
            "_in_sum": torch.zeros(mod.in_features, device=w.device, dtype=torch.float64),
            "_in_abs_sum": torch.zeros(mod.in_features, device=w.device, dtype=torch.float64),
            "_in_sq_sum": torch.zeros(mod.in_features, device=w.device, dtype=torch.float64),
            "_in_max": torch.zeros(mod.in_features, device=w.device, dtype=torch.float32),
            "_tokens": 0,
            "_recon_err_sq": 0.0,
            "_ref_out_sq": 0.0,
        }

    def make_hook(name: str, mod: nn.Linear):
        st = acc[name]
        w_orig = mod.weight.detach()

        def hook(_m, args, kwargs, output):
            x = args[0] if args else kwargs["input"]
            x2 = x.reshape(-1, x.shape[-1]).float()
            y2 = output.reshape(-1, output.shape[-1]).float()
            st["_tokens"] += x2.shape[0]
            st["_in_sum"].add_(x2.sum(dim=0, dtype=torch.float64))
            st["_in_abs_sum"].add_(x2.abs().sum(dim=0, dtype=torch.float64))
            st["_in_sq_sum"].add_((x2 * x2).sum(dim=0, dtype=torch.float64))
            st["_in_max"].copy_(torch.maximum(st["_in_max"], x2.abs().amax(dim=0)))
            # Compute local output reconstruction error of 50% rowwise Wanda on this module
            keep = wanda_masks[name].to(device=w_orig.device)
            w_pruned = w_orig * keep.to(dtype=w_orig.dtype)
            y_pruned = torch.nn.functional.linear(x, w_pruned, mod.bias).reshape(-1, y2.shape[-1]).float()
            diff = y_pruned - y2
            st["_recon_err_sq"] += float((diff * diff).sum(dtype=torch.float64).item())
            st["_ref_out_sq"] += float((y2 * y2).sum(dtype=torch.float64).item())

        return hook

    with ExitStack() as stack:
        for name, mod in modules.items():
            h = mod.register_forward_hook(make_hook(name, mod), with_kwargs=True)
            stack.callback(h.remove)
        for i in range(probe_ids.shape[0]):
            batch = probe_ids[i:i + 1].to(device)
            model(input_ids=batch, use_cache=False, logits_to_keep=1)
        torch.cuda.synchronize(device)

    extra = {}
    for name, st in acc.items():
        n = max(1, st["_tokens"])
        in_mean = st["_in_sum"] / n
        in_var = (st["_in_sq_sum"] / n - in_mean * in_mean).clamp_min(0.0)
        in_std = in_var.sqrt().float().cpu()
        in_l1 = (st["_in_abs_sum"] / n).float().cpu()
        in_max = st["_in_max"].float().cpu()
        recon_rel = (st["_recon_err_sq"] / max(st["_ref_out_sq"], 1e-12)) ** 0.5
        extra[name] = {
            "module_family": st["module_family"],
            "component": st["component"],
            "input_cv": st["input_cv"],
            "output_cv": st["output_cv"],
            "input_max_over_mean": float(in_max.max().item() / max(float(in_l1.mean().item()), 1e-8)),
            "wanda_outlier_ratio_5x": st["wanda_outlier_ratio_5x"],
            "wanda_outlier_ratio_10x": st["wanda_outlier_ratio_10x"],
            "weight_abs_mean": st["weight_abs_mean"],
            "weight_std": st["weight_std"],
            "wanda_50_recon_rel_err": float(recon_rel),
            "wanda_target_recon_rel_err": float(recon_rel),
            "input_l1": in_l1,
            "input_max": in_max,
            "input_std": in_std,
            "weight_row_l1": st["weight_row_l1"],
            "weight_col_l1": st["weight_col_l1"],
        }

    out_path = observed_dir / "module_extra_stats.pt"
    torch.save(extra, out_path)
    elapsed = perf_counter() - start
    print(f"Saved enriched stats for {len(extra)} modules to {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {elapsed:.1f}s")
    # Print a quick summary by module_family
    by_fam = {}
    for m, d in extra.items():
        by_fam.setdefault(d["module_family"], []).append(d)
    for fam, rows in sorted(by_fam.items()):
        avg_err = sum(r["wanda_50_recon_rel_err"] for r in rows) / len(rows)
        avg_out5 = sum(r["wanda_outlier_ratio_5x"] for r in rows) / len(rows)
        print(f"  {fam:12s} ({len(rows):3d} mods): avg wanda50_recon_err={avg_err:.4f}, avg outlier_5x={avg_out5:.5f}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observed", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--probe-windows", type=int, default=16)
    parser.add_argument("--probe-seq-len", type=int, default=512)
    parser.add_argument("--target-sparsity", type=float, default=0.5)
    args = parser.parse_args()
    enrich(args.observed, device=args.device, probe_windows=args.probe_windows, probe_seq_len=args.probe_seq_len, target_sparsity=args.target_sparsity)


if __name__ == "__main__":
    main()
