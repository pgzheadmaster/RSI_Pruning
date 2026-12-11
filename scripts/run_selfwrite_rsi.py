"""Modular SelfWrite-RSI: Observe -> Self-Pruning + Dynamic Zeroed-Weight Revival + Self-Distillation Recovery.

Runs the full recursive ladder (25% -> 50% -> 60% -> 70%) completely in-memory:
- Clean Direction-A Harness: ONLY universal observables (W, W_parent, grad, mask, parent_mask,
  live input_l2/output_l2, block_index, module_family, component, live post-prune drift_report)
  + standard PyTorch & torch.nn.functional (F). ZERO SOTA pruning/rewiring menus!
- On-Policy SelfWrite Recovery Data: at each generation g, the CURRENT sparse parent M_{g-1}
  generates 50% on-policy self-distillation rollouts interleaved 1:1 with 50% unlabeled C4
  (total 512x512 = 262,144 tokens = 1 exact epoch at 64 steps x grad_accum=4, ZERO QA leakage).
- Modular Single-Phase Mutation: each generation runs 3 targeted rounds where M_{g-1} edits ONLY
  1 focused phase at a time (12-20 lines!) and AST-merges into the current best policy:
    Round 1: Non-Uniform Pruning (`allocate_sparsity`, `score_weights`, `get_grouping`)
    Round 2: Dynamic Topology Rewiring (`rewire_schedule`, `rewire_scores`)
    Round 3: Adaptive Self-Recovery (`select_recovery_targets`, `compute_recovery_loss`, `recovery_config`)
- Deterministic Acceptance Gate + instant CPU winner-weight snapshot (zero redundant re-training).
"""

from __future__ import annotations

import argparse
import ast
from contextlib import ExitStack
from difflib import SequenceMatcher
import gc
import json
import math
from pathlib import Path
import re
from time import perf_counter

import torch

from diagnosis.best_of_k_editor import _ast_digest, _sample_one
from diagnosis.validator import _load_policy
from observe.structure import _text_blocks
from pruning.allocation import _validate_counts
from pruning.bounded_allocation import project_target_sparsities
from pruning.evaluation import _load_model
from pruning.gate_metrics import GateMetrics
from pruning.history_archive import append_generation, save_history, select_context
from pruning.live_programs import _proportional_counts, read_json, write_json
from pruning.masked_recovery import (
    build_mixed_recovery_sequences,
    default_kl_loss,
    default_recovery_config,
    default_rewire_schedule,
    default_rewire_scores,
    default_select_targets,
    dry_run_recovery_policy,
    prepare_recovery_cache,
    run_masked_recovery,
)
from pruning.packed import PackedParent
from pruning.policy_evaluation import proxy_metrics
from pruning.policy_execution import _slab_mask_fast


REPO = Path("/home/ljx/RSI_Prune")
OBS25 = REPO / "outputs/ornith-recursive-25-50-20261205-202752/observe-25"
REF50 = REPO / "outputs/ornith-unified-wanda-20261207-164908"
FEEDBACK_DIR = REPO / "outputs/ornith-policy-feedback-probe-20261207-142704"
GATE_DIR = Path("/home/ljx/data/benchmark/gate")

SYM_KL_TOL = 1.03
PPL_TOL = 1.02
DRIFT_TOL = 1.01

ALL_POLICY_FNS = (
    "score_weights",
    "allocate_sparsity",
    "get_grouping",
    "select_recovery_targets",
    "compute_recovery_loss",
    "recovery_config",
    "rewire_schedule",
    "rewire_scores",
)

BASELINE_ANCHOR_CODE = """def score_weights(api, module):
    W = api.weight(module).float()
    info = api.structure(module)
    return W.abs() * info["input_l2"].unsqueeze(0)

def allocate_sparsity(api, modules, target_sparsity):
    return {m: target_sparsity for m in modules}

def get_grouping(api, module):
    return "rowwise"

def select_recovery_targets(api, modules, drift_report):
    return {m: 1.0 for m in modules}

def compute_recovery_loss(logits, teacher_logits, hidden, teacher_hidden, labels):
    return F.kl_div(F.log_softmax(logits, dim=-1), F.softmax(teacher_logits, dim=-1), reduction="batchmean") / logits.shape[1]

def recovery_config(api, drift_report, total_steps):
    return {"lr": 1.5e-5, "weight_decay": 0.0, "grad_clip": 1.0, "schedule": "cosine", "warmup_frac": 0.1}

def rewire_schedule(api, drift_report, total_steps):
    return {}

def rewire_scores(api, module, W, W_parent, grad, mask, parent_mask):
    return grad.abs(), W.abs()
"""

MODULAR_PHASES = (
    {
        "name": "Phase 1: Non-Uniform Pruning",
        "target_fns": ("score_weights", "allocate_sparsity", "get_grouping"),
        "directive": (
            "Improve ONLY the pruning phase (`allocate_sparsity`, `score_weights`, `get_grouping`). "
            "Use `api.structure(m)` (such as `block_index`, `module_family`, `layer_type`, `input_cv`, `output_cv`, "
            "`weight_std`, `parent_sparsity`) and `ops.allocate_from_sensitivity` or direct per-module sparsity rates "
            "within bounds to protect the most sensitive blocks/families while shifting sparsity to redundant modules."
        ),
    },
    {
        "name": "Phase 2: Dynamic Zeroed-Weight Revival (Topology Rewiring)",
        "target_fns": ("rewire_schedule", "rewire_scores"),
        "directive": (
            "Improve ONLY the pruning-specific dynamic topology rewiring phase (`rewire_schedule` and `rewire_scores`). "
            "During recovery, gradients flow to zeroed weights (`grad` on `parent_mask & ~mask`). Decide WHEN (up to 4 "
            "early/mid steps in `[0..total_steps-1]`), HOW MUCH (`swap_frac` in `(0, 0.03]`), and with WHAT initialization "
            "scale (`revive_alpha` in `[0.0, 0.25]`) to revive wrongly-pruned weights while dropping equal counts of weak "
            "live weights (`revive_score`, `drop_score`), keeping exact sparsity 100% invariant."
        ),
    },
    {
        "name": "Phase 3: Adaptive Self-Recovery",
        "target_fns": ("select_recovery_targets", "compute_recovery_loss", "recovery_config"),
        "directive": (
            "Improve ONLY the masked self-recovery phase (`select_recovery_targets`, `compute_recovery_loss`, `recovery_config`). "
            "Use live `drift_report` to allocate per-block/family lr multipliers (and optionally unfreeze 1D RMSNorms via "
            "`'__norms__': mult`), tune `lr` in `[1e-6, 2e-4]` and schedule, or refine the distillation/hidden-alignment loss."
        ),
    },
)


def _extract_patch_and_hypothesis(raw_text: str, target_fns: tuple[str, ...]) -> tuple[str, str]:
    """Extract hypothesis line and Python block containing at least one of target_fns."""
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    hyp = "Modular policy refinement"
    for line in text.splitlines():
        s = line.strip()
        if s.upper().startswith("HYPOTHESIS:"):
            hyp = s.split(":", 1)[1].strip()
            break
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    candidates = blocks if blocks else [text]
    for blk in reversed(candidates):
        if any(f"def {fn}(" in blk for fn in target_fns):
            return blk.strip() + "\n", hyp
    raise ValueError(f"No Python code block defining any of {target_fns} found.")


def _extract_fn_sources(code: str) -> dict[str, str]:
    """Parse top-level function definitions from Python source and return {name: exact_source_segment}."""
    tree = ast.parse(code)
    lines = code.splitlines(keepends=True)
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            seg = "".join(lines[node.lineno - 1 : node.end_lineno]).strip()
            out[node.name] = seg
    return out


def _merge_policy_patch(base_code: str, patch_code: str, target_fns: tuple[str, ...]) -> str:
    """AST-merge ONLY the targeted functions from `patch_code` into `base_code`, preserving all untouched functions."""
    base_fns = _extract_fn_sources(base_code)
    patch_fns = _extract_fn_sources(patch_code)
    updated = 0
    for fn in target_fns:
        if fn in patch_fns:
            base_fns[fn] = patch_fns[fn]
            updated += 1
    if updated == 0:
        raise ValueError(f"Patch did not define any target function from {target_fns}.")
    ordered = [base_fns[fn] for fn in ALL_POLICY_FNS if fn in base_fns]
    return "\n\n".join(ordered) + "\n"


def _module_family(name: str) -> str:
    if ".linear_attn." in name:
        return "linear_attn"
    if ".self_attn." in name:
        return "self_attn"
    if ".mlp." in name:
        return "mlp"
    return "other"


def _module_component(name: str) -> str:
    return f"{_module_family(name)}.{name.split('.')[-1]}"


@torch.inference_mode()
def observe_live_stats(model, cal_ids: torch.Tensor, module_names: list[str], parent_masks: dict[str, torch.Tensor], *, num_seqs: int = 32, seq_len: int = 512, batch_size: int = 2) -> tuple[dict, dict]:
    """Compute pure universal observables (input_l2, output_l2, weight stats, parent_sparsity) on live parent M_{g-1}."""
    t0 = perf_counter()
    model.eval()
    if hasattr(model, "model") and hasattr(model.model, "rope_deltas"):
        model.model.rope_deltas = None
    device = model.get_input_embeddings().weight.device
    _, blocks = _text_blocks(model, None)
    layer_types = {i: getattr(b, "layer_type", type(b).__name__) for i, (_, b) in enumerate(blocks.named_children())}

    chunks = []
    for row in cal_ids:
        for s in range(0, row.numel() - seq_len + 1, seq_len):
            chunks.append(row[s:s + seq_len])
            if len(chunks) >= num_seqs:
                break
        if len(chunks) >= num_seqs:
            break
    seqs = torch.stack(chunks, dim=0).to(dtype=torch.long)

    in_sq, out_sq = {}, {}
    def make_hook(mname):
        def hook(_mod, inp, out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            y = (out[0] if isinstance(out, tuple) else out).detach()
            y = y.reshape(-1, y.shape[-1]).float()
            x2 = x.square().sum(dim=0)
            y2 = y.square().sum(dim=0)
            if mname in in_sq:
                in_sq[mname].add_(x2)
                out_sq[mname].add_(y2)
            else:
                in_sq[mname] = x2
                out_sq[mname] = y2
        return hook

    with ExitStack() as stack:
        for m in module_names:
            h = model.get_submodule(m).register_forward_hook(make_hook(m))
            stack.callback(h.remove)
        for i in range(0, seqs.shape[0], batch_size):
            model(input_ids=seqs[i:i + batch_size].to(device=device), use_cache=False)

    modules_cfg, norms = {}, {}
    for m in module_names:
        mod = model.get_submodule(m)
        w = mod.weight.detach().float()
        rows, cols = w.shape
        wc = rows * cols
        pm = parent_masks[m]
        pp = int(wc - pm.sum().item())
        blk = int(m.split(".layers.")[1].split(".")[0])
        in_l2 = in_sq[m].sqrt().to("cpu")
        out_l2 = out_sq[m].sqrt().to("cpu")
        norms[m] = {"input": in_l2, "output": out_l2}
        live_w = w[pm.to(device=w.device)]
        modules_cfg[m] = {
            "name": m,
            "block_index": blk,
            "layer_type": layer_types.get(blk, "unknown"),
            "module_family": _module_family(m),
            "component": _module_component(m),
            "weight_shape": [rows, cols],
            "weight_count": wc,
            "parent_pruned": pp,
            "parent_sparsity": pp / wc,
            "input_cv": float((in_l2.std() / in_l2.mean().clamp_min(1e-8)).item()),
            "output_cv": float((out_l2.std() / out_l2.mean().clamp_min(1e-8)).item()),
            "weight_abs_mean": float(live_w.abs().mean().item()) if live_w.numel() else 0.0,
            "weight_std": float(live_w.std().item()) if live_w.numel() > 1 else 0.0,
        }
    del in_sq, out_sq
    torch.cuda.empty_cache()
    print(f"[observe_live_stats] Observed {len(module_names)} modules on live parent in {perf_counter()-t0:.1f}s", flush=True)
    return modules_cfg, norms


class _LiveAPI:
    def __init__(self, model, modules_cfg, norms, parent_masks, context, device):
        self._model = model
        self._modules_cfg = modules_cfg
        self._norms = norms
        self._parent_masks = parent_masks
        self._context = context
        self._device = device
        self._struct_cache = {}

    def context(self):
        return dict(self._context)

    def structure(self, module: str):
        c = self._struct_cache.get(module)
        if c is not None:
            return c
        out = {
            **self._modules_cfg[module],
            "input_l2": self._norms[module]["input"].to(device=self._device),
            "output_l2": self._norms[module]["output"].to(device=self._device),
        }
        self._struct_cache[module] = out
        return out

    def weight(self, module: str, selection=None):
        w = self._model.get_submodule(module).weight.detach().clone()
        return w[selection] if selection is not None else w

    def parent_mask(self, module: str):
        return self._parent_masks[module].to(device=self._device)


class SelfWriteEvaluator:
    """In-process evaluator: prune -> live Observe -> model-authored dynamic rewiring + recovery -> proxy verify -> restore."""

    def __init__(self, *, model, tokenizer, module_names, modules_cfg, norms, parent_masks, target_sparsity, bounds, proxy_tokens, cal_ids, total_steps, batch_size, device, use_selfgen: bool = True, gen_seed: int = 42):
        self.model = model
        self.module_names = list(module_names)
        self.modules_cfg = modules_cfg
        self.norms = norms
        self.parent_masks = parent_masks
        self.bounds = list(bounds)
        self.proxy_tokens = proxy_tokens
        self.total_steps = total_steps
        self.batch_size = batch_size
        self.device = torch.device(device)

        total_w = sum(modules_cfg[m]["weight_count"] for m in self.module_names)
        parent_p = sum(modules_cfg[m]["parent_pruned"] for m in self.module_names)
        target_p = int(round(total_w * target_sparsity))
        self.target_pruned = target_p
        self.context = {
            "total_weights": total_w,
            "parent_pruned": parent_p,
            "parent_sparsity": parent_p / total_w,
            "target_pruned": target_p,
            "target_sparsity": target_sparsity,
            "reference_rate_of_remaining": (target_p - parent_p) / max(1, total_w - parent_p),
        }
        self.api = _LiveAPI(model, modules_cfg, norms, parent_masks, self.context, self.device)

        # Back up parent model weights (248 Linears + 1D norms) on CPU RAM for instant restoration
        t0 = perf_counter()
        self._backup_params = {}
        for name, p in model.named_parameters():
            if name.removesuffix(".weight") in modules_cfg or ("norm" in name.lower() and p.ndim == 1):
                self._backup_params[name] = p.detach().to("cpu", copy=True)
        print(f"[SelfWriteEvaluator] Backed up {len(self._backup_params)} tensors to CPU RAM in {perf_counter()-t0:.1f}s", flush=True)

        # Build on-policy mixed recovery corpus (50% C4 + 50% Self-Generated from CURRENT parent M_{g-1}!)
        mixed_seqs = None
        if use_selfgen:
            mixed_seqs = build_mixed_recovery_sequences(
                model, tokenizer, cal_ids, num_c4=256, num_selfgen=256, seq_len=512,
                gen_batch_size=32, temperature=0.8, top_p=0.95, seed=gen_seed,
            )

        self.parent_scores, self.proxy_teacher, self.parent_blocks = proxy_metrics(model, proxy_tokens, drift_windows=4)
        self.recovery_cache = prepare_recovery_cache(
            model, cal_ids, num_seqs=512, seq_len=512, top_k=128, batch_size=4, override_seqs=mixed_seqs,
        )
        del mixed_seqs
        self.anchor = None
        self._best_snapshot_params: dict[str, torch.Tensor] | None = None
        self._best_snapshot_masks: dict[str, torch.Tensor] | None = None
        self._best_snapshot_id: str | None = None

    def restore_parent(self):
        with torch.no_grad():
            for name, cpu_t in self._backup_params.items():
                self.model.get_parameter(name).data.copy_(cpu_t, non_blocking=False)

    def snapshot_current_as_best(self, cand_id: str, final_masks: dict[str, torch.Tensor]):
        """Save current recovered GPU weights + masks in CPU RAM (overwriting prior best) so zero redundant re-training is needed!"""
        with torch.no_grad():
            if self._best_snapshot_params is None:
                self._best_snapshot_params = {
                    name: self.model.get_parameter(name).detach().to("cpu", copy=True)
                    for name in self._backup_params
                }
            else:
                for name, buf in self._best_snapshot_params.items():
                    buf.copy_(self.model.get_parameter(name).detach(), non_blocking=False)
        self._best_snapshot_masks = {m: km.clone() for m, km in final_masks.items()}
        self._best_snapshot_id = cand_id

    def apply_best_snapshot(self) -> tuple[str, dict[str, torch.Tensor]]:
        if self._best_snapshot_params is None or self._best_snapshot_masks is None:
            raise RuntimeError("No best snapshot available.")
        with torch.no_grad():
            for name, cpu_t in self._best_snapshot_params.items():
                self.model.get_parameter(name).data.copy_(cpu_t, non_blocking=False)
        return self._best_snapshot_id, self._best_snapshot_masks

    def _build_masks_and_apply(self, policy: dict) -> tuple[dict[str, torch.Tensor], dict]:
        proposals = policy["allocate_sparsity"](self.api, tuple(self.module_names), self.context["target_sparsity"])
        counts, _ = project_target_sparsities(proposals, self.modules_cfg, self.target_pruned, self.bounds)
        _validate_counts(counts, self.modules_cfg, self.target_pruned)

        keep_masks = {}
        fam_w, fam_p, block_w, block_p, block_type = {}, {}, {}, {}, {}
        total_p = 0
        with torch.inference_mode():
            for m in self.module_names:
                info = self.modules_cfg[m]
                rows, cols = info["weight_shape"]
                additional = int(counts[m]) - int(info["parent_pruned"])
                pmask = self.parent_masks[m].to(device=self.device)
                scores = policy["score_weights"](self.api, m)
                if not isinstance(scores, torch.Tensor) or tuple(scores.shape) != (rows, cols) or not bool(torch.isfinite(scores).all().item()):
                    raise ValueError(f"{m}: invalid score_weights output.")
                scores = scores.to(device=self.device)
                if additional == 0:
                    km = pmask
                else:
                    g = policy["get_grouping"](self.api, m)
                    if g == "rowwise":
                        budgets = _proportional_counts(pmask.sum(dim=1).tolist(), additional)
                        km = _slab_mask_fast(scores, "rowwise", budgets, pmask)
                    elif g == "columnwise":
                        budgets = _proportional_counts(pmask.sum(dim=0).tolist(), additional)
                        km = _slab_mask_fast(scores, "columnwise", budgets, pmask)
                    elif g == "global":
                        km = _slab_mask_fast(scores, "global", [additional], pmask)
                    else:
                        raise ValueError(f"{m}: unsupported grouping {g!r}.")
                self.model.get_submodule(m).weight.data.mul_(km)
                keep_masks[m] = km.to("cpu")
                total_p += int(km.numel() - km.sum().item())

                fam = info["module_family"]
                wc = info["weight_count"]
                r = counts[m] / wc
                fam_w[fam] = fam_w.get(fam, 0) + wc
                fam_p[fam] = fam_p.get(fam, 0.0) + wc * r
                b = info["block_index"]
                block_w[b] = block_w.get(b, 0) + wc
                block_p[b] = block_p.get(b, 0.0) + wc * r
                block_type[b] = info["layer_type"]

        if total_p != self.target_pruned:
            raise RuntimeError(f"Sparsity mismatch: {total_p} != {self.target_pruned}")
        return keep_masks, {
            "family_avg_sparsity": {f: round(fam_p[f] / max(1, fam_w[f]), 5) for f in sorted(fam_w)},
            "sparsity_range": [
                round(min(counts[m] / self.modules_cfg[m]["weight_count"] for m in self.module_names), 4),
                round(max(counts[m] / self.modules_cfg[m]["weight_count"] for m in self.module_names), 4),
            ],
            "_block_w": block_w, "_block_p": block_p, "_block_type": block_type,
        }

    def _build_drift_report(self, scores: dict, alloc_info: dict) -> dict:
        block_drift = scores.get("block_drift") or []
        enriched = []
        prev_l2 = 0.0
        for item in block_drift:
            b = item["block"]
            cur_l2 = item["rel_l2_drift"]
            enriched.append({
                "block": b,
                "layer_type": alloc_info["_block_type"].get(b, "unknown"),
                "avg_sparsity": round(alloc_info["_block_p"].get(b, 0.0) / max(1, alloc_info["_block_w"].get(b, 1)), 4),
                "rel_l2_drift": round(cur_l2, 6),
                "delta_rel_l2_drift": round(cur_l2 - prev_l2, 6),
            })
            prev_l2 = cur_l2
        by_delta = sorted(enriched, key=lambda x: x["delta_rel_l2_drift"], reverse=True)
        return {
            "post_prune_ppl": round(float(scores["ppl"]), 5),
            "post_prune_sym_kl": round(float(scores["sym_kl"]), 6),
            "post_prune_fwd_kl": round(float(scores["relative_kl"]), 6),
            "post_prune_rev_kl": round(float(scores["reverse_kl"]), 6),
            "post_prune_hidden_drift": round(float(scores["final_hidden_rel_l2"]), 6),
            "family_avg_sparsity": alloc_info["family_avg_sparsity"],
            "block_drifts": enriched,
            "top5_drift_blocks": by_delta[:5],
        }

    def dry_run_verify(self, source: str, sample_drift_report: dict) -> dict:
        if len(source) > 20_000:
            raise ValueError("Policy exceeds 20,000 characters.")
        policy = _load_policy(source)
        proposals = policy["allocate_sparsity"](self.api, tuple(self.module_names), self.context["target_sparsity"])
        counts, _ = project_target_sparsities(proposals, self.modules_cfg, self.target_pruned, self.bounds)
        _validate_counts(counts, self.modules_cfg, self.target_pruned)
        for m in (self.module_names[0], self.module_names[len(self.module_names) // 2]):
            s = policy["score_weights"](self.api, m)
            shape = tuple(self.modules_cfg[m]["weight_shape"])
            if not isinstance(s, torch.Tensor) or tuple(s.shape) != shape or not bool(torch.isfinite(s).all().item()):
                raise ValueError(f"{m}: invalid score_weights shape/values.")
            g = policy["get_grouping"](self.api, m)
            if g not in ("rowwise", "columnwise", "global"):
                raise ValueError(f"{m}: unsupported grouping {g!r}.")
        rec_dry = dry_run_recovery_policy(policy, self.api, self.module_names, sample_drift_report, self.total_steps, self.device)
        rates = [counts[m] / self.modules_cfg[m]["weight_count"] for m in self.module_names]
        return {"sp_range": [round(min(rates), 4), round(max(rates), 4)], **rec_dry}

    def evaluate_candidate(self, source: str, *, cand_id: str, best_score_so_far: float | None = None) -> dict:
        """Full SelfWrite cycle: prune -> live Observe -> dynamic rewiring + recovery -> proxy verify -> snapshot if best -> restore."""
        t0 = perf_counter()
        policy = _load_policy(source)
        try:
            keep_masks, alloc_info = self._build_masks_and_apply(policy)
            with torch.inference_mode():
                pre_scores, _ = proxy_metrics(self.model, self.proxy_tokens, self.proxy_teacher, parent_blocks=self.parent_blocks)
            drift_report = self._build_drift_report(pre_scores, alloc_info)

            parent_w_map = {m: self._backup_params[f"{m}.weight"] for m in self.module_names}
            rec_info, final_masks = run_masked_recovery(
                self.model, keep_masks, self.recovery_cache,
                api=self.api, drift_report=drift_report,
                select_fn=policy.get("select_recovery_targets") or default_select_targets,
                loss_fn=policy.get("compute_recovery_loss") or default_kl_loss,
                config_fn=policy.get("recovery_config") or default_recovery_config,
                rewire_schedule_fn=policy.get("rewire_schedule") or default_rewire_schedule,
                rewire_scores_fn=policy.get("rewire_scores") or default_rewire_scores,
                parent_weights=parent_w_map,
                parent_masks=self.parent_masks,
                total_steps=self.total_steps, batch_size=self.batch_size, grad_accum=4,
                return_final_masks=True,
            )

            with torch.inference_mode():
                post_scores, _ = proxy_metrics(self.model, self.proxy_tokens, self.proxy_teacher, parent_blocks=self.parent_blocks)
            post_drift = self._build_drift_report(post_scores, alloc_info)

            out = {
                "post_prune": {
                    "ppl": drift_report["post_prune_ppl"],
                    "sym_kl": drift_report["post_prune_sym_kl"],
                    "hidden_drift": drift_report["post_prune_hidden_drift"],
                    "top5_drift_blocks": drift_report["top5_drift_blocks"],
                },
                "recovery": rec_info,
                "ppl": round(float(post_scores["ppl"]), 5),
                "sym_kl": round(float(post_scores["sym_kl"]), 6),
                "forward_kl": round(float(post_scores["relative_kl"]), 6),
                "reverse_kl": round(float(post_scores["reverse_kl"]), 6),
                "final_hidden_rel_l2": round(float(post_scores["final_hidden_rel_l2"]), 6),
                "family_avg_sparsity": alloc_info["family_avg_sparsity"],
                "sparsity_range": alloc_info["sparsity_range"],
                "top5_post_drift_blocks": post_drift["top5_drift_blocks"],
                "total_seconds": round(perf_counter() - t0, 2),
                "_full_drift_report": drift_report,
            }
            if self.anchor is None:
                # Snapshot anchor as initial best floor!
                self.snapshot_current_as_best(cand_id, final_masks)
            else:
                sym_r = post_scores["sym_kl"] / self.anchor["sym_kl"]
                drift_r = post_scores["final_hidden_rel_l2"] / self.anchor["final_hidden_rel_l2"]
                ppl_r = post_scores["ppl"] / self.anchor["ppl"]
                sc = round(0.5 * sym_r + 0.5 * drift_r, 6)
                gpass = (ppl_r <= PPL_TOL) and (sym_r <= SYM_KL_TOL) and (drift_r <= DRIFT_TOL)
                out.update({
                    "score_vs_anchor": sc,
                    "guardrail_pass": gpass,
                    "sym_kl_ratio": round(sym_r, 6),
                    "hidden_drift_ratio": round(drift_r, 6),
                    "ppl_ratio": round(ppl_r, 6),
                })
                if gpass and (best_score_so_far is None or sc < best_score_so_far):
                    self.snapshot_current_as_best(cand_id, final_masks)
            return out
        finally:
            self.restore_parent()


def _format_modular_prompt(*, gen: int, parent_pct: int, target_pct: int, bounds: list[float], total_steps: int, anchor: dict, best_entry: dict, leaderboard: list[dict], lessons: list[str], phase: dict, round_idx: int, total_rounds: int) -> str:
    lb_lines = []
    for r in leaderboard:
        tag = " [BEST]" if r["id"] == best_entry["id"] else ""
        lb_lines.append(
            f"  - {r['id']:10s}: score={r['score']:.5f} pass={str(r['pass']):5s} "
            f"sym_r={r['sym_r']:.4f} drift_r={r['drift_r']:.4f} ppl={r['ppl']:.4f} "
            f"(flips={r.get('flips', 0.0):.2f}%, sp={r.get('sp_range', [])}) | {r['note'][:58]}{tag}"
        )
    top_pre = best_entry.get("top5_pre_drift") or []
    top_post = best_entry.get("top5_post_drift") or []
    pre_str = ", ".join(f"L{b['block']}({b['layer_type'][:3]}, sp={b['avg_sparsity']:.3f}, dL2=+{b['delta_rel_l2_drift']:.4f})" for b in top_pre[:4])
    post_str = ", ".join(f"L{b['block']}({b['layer_type'][:3]}, dL2=+{b['delta_rel_l2_drift']:.4f})" for b in top_post[:4])
    lessons_str = "\n".join(f"  - {l}" for l in lessons[-4:]) if lessons else "  (none yet)"

    target_fns = phase["target_fns"]
    best_fns = _extract_fn_sources(best_entry["code"])
    editable_snippet = "\n\n".join(best_fns[fn] for fn in target_fns if fn in best_fns)
    fn_list_str = ", ".join(f"`{fn}`" for fn in target_fns)

    return f"""Gen {gen} Round {round_idx}/{total_rounds} — {phase['name']}: You are a {parent_pct}%-sparse Ornith-1.5-9B model performing Modular SelfWrite-RSI to {target_pct}% cumulative unstructured sparsity (bounds {bounds}, exact zero-mask locked, {total_steps} SR-Adafactor steps on 50% C4 + 50% your own on-policy generations).

=== Objective (LOWER IS BETTER; Uniform Wanda + Static Pure-KL = 1.00000) ===
score_vs_anchor = 0.5 * (sym_kl / {anchor['sym_kl']:.5f}) + 0.5 * (hidden_drift / {anchor['final_hidden_rel_l2']:.5f})
Guardrail (must pass ALL 3): ppl_ratio <= {PPL_TOL}, sym_kl_ratio <= {SYM_KL_TOL}, hidden_drift_ratio <= {DRIFT_TOL}.

=== Leaderboard ===
{chr(10).join(lb_lines)}

=== Live Observe Diagnostics of Current Best (`{best_entry['id']}`, score={best_entry['score']:.5f}) ===
  Post-prune Top-4 drift blocks:    {pre_str}
  Post-recovery Top-4 drift blocks: {post_str}
  Family avg sparsity: {best_entry.get('family_avg_sparsity')}

=== Current Code for THIS Phase ONLY ({fn_list_str}) — All other functions stay frozen at `{best_entry['id']}` ===
```python
{editable_snippet}
```

=== Prior Lessons ===
{lessons_str}

=== API Reference (preloaded: `torch`, `F`, `math`, `ops`; NO imports needed) ===
- `info = api.structure(m)`: `input_l2`, `output_l2`, `block_index` (0..31), `layer_type`, `module_family` ('linear_attn'/'self_attn'/'mlp'), `component`, `parent_sparsity`, `input_cv`, `output_cv`, `weight_abs_mean`, `weight_std`.
- `drift_report`: `post_prune_ppl`, `post_prune_sym_kl`, `post_prune_hidden_drift`, `family_avg_sparsity`, `block_drifts` (list of 32 dicts: `block`, `layer_type`, `avg_sparsity`, `rel_l2_drift`, `delta_rel_l2_drift`), `top5_drift_blocks`.
- `rewire_schedule(api, drift_report, total_steps)` -> dict `{{step_int: {{'swap_frac': [0.0..0.03], 'revive_alpha': [0.0..0.25]}}}}` (at most 4 steps in `0..{total_steps-1}`).
- `rewire_scores(api, module, W, W_parent, grad, mask, parent_mask)` -> `(revive_score, drop_score)` tensors matching `W.shape` (higher `revive_score` on `parent_mask & ~mask` -> revived with `revive_alpha * W_parent`; lower `drop_score` on `mask` -> dropped to 0.0; set skipped dead entries to `-float('inf')`).
- `select_recovery_targets(api, modules, drift_report)` -> dict `{{module_name: mult in [0..10], optional '__norms__': mult}}`.
- `recovery_config(api, drift_report, total_steps)` -> dict `{{'lr': [1e-6..2e-4], 'weight_decay': [0..0.1], 'grad_clip': [0.1..10], 'schedule': 'cosine'|'linear'|'constant', 'warmup_frac': [0..0.3]}}`.
- `ops`: `allocate_from_sensitivity(modules, sens, target_sparsity, strength=0.05, lower={bounds[0]}, upper={bounds[1]}, use_rank=False)`.

=== Phase Directive ===
{phase['directive']}

=== Output Format (STRICT) ===
Write one concise line `HYPOTHESIS: <what you changed in this phase and why>`, followed by ONE ```python ... ``` block defining ONLY {fn_list_str} at top level (keep it concise, 10-30 lines; untouched functions are merged automatically).
"""


def _self_debug_patch(model, tokenizer, patch_code: str, target_fns: tuple[str, ...], error_msg: str, seed: int) -> tuple[str, int]:
    fn_list = ", ".join(f"`{fn}`" for fn in target_fns)
    prompt = f"""Your modular patch for {fn_list} failed the fast dry-run verifier.

=== Your Previous Patch ===
```python
{patch_code.strip()}
```

=== Verifier Error ===
{error_msg}

Fix ONLY the bug(s) and output one line `HYPOTHESIS: <what you fixed>` followed by ONE ```python ... ``` block defining ONLY {fn_list} at top level."""
    return _sample_one(model, tokenizer, prompt, temperature=0.4, top_p=0.9, max_thinking_tokens=320, max_new_tokens=960, seed=seed)


def run_generation(
    *,
    gen: int,
    model,
    tokenizer,
    module_names: list[str],
    parent_masks: dict[str, torch.Tensor],
    target_sparsity: float,
    bounds: list[float],
    cal_ids: torch.Tensor,
    proxy_tokens: torch.Tensor,
    history: dict,
    out_dir: Path,
    device: str,
    total_steps: int,
    samples_per_round: int,
    evals_per_round: int,
    temperature: float,
    use_selfgen: bool,
) -> tuple[dict, dict[str, torch.Tensor], dict]:
    """Run one full Modular SelfWrite-RSI generation; leaves `model` updated with winning recovered child weights!"""
    out_dir.mkdir(parents=True, exist_ok=True)
    t_gen = perf_counter()
    parent_pct = int(round(sum(m.numel() - int(m.sum().item()) for m in parent_masks.values()) / sum(m.numel() for m in parent_masks.values()) * 100))
    target_pct = int(round(target_sparsity * 100))
    print(f"\n==================== MODULAR SELFWRITE-RSI GEN {gen}: {parent_pct}% -> {target_pct}% (steps={total_steps}, bounds={bounds}) ====================", flush=True)

    modules_cfg, norms = observe_live_stats(model, cal_ids, module_names, parent_masks, num_seqs=32, seq_len=512, batch_size=2)
    ev = SelfWriteEvaluator(
        model=model, tokenizer=tokenizer, module_names=module_names, modules_cfg=modules_cfg, norms=norms,
        parent_masks=parent_masks, target_sparsity=target_sparsity, bounds=bounds,
        proxy_tokens=proxy_tokens, cal_ids=cal_ids, total_steps=total_steps, batch_size=2,
        device=device, use_selfgen=use_selfgen, gen_seed=42 + gen * 100,
    )

    # 1. Measure Anchor (Uniform Wanda + Static Pure-KL on 50/50 C4+SelfGen, 64 steps)
    print(f"[Gen {gen}] Measuring anchor (Uniform Wanda + Static Pure-KL, {total_steps} steps)...", flush=True)
    anc_fb = ev.evaluate_candidate(BASELINE_ANCHOR_CODE, cand_id="anchor")
    sample_drift_report = anc_fb.pop("_full_drift_report")
    ev.anchor = {
        "ppl": anc_fb["ppl"],
        "sym_kl": anc_fb["sym_kl"],
        "final_hidden_rel_l2": anc_fb["final_hidden_rel_l2"],
    }
    print(
        f"[Gen {gen}] Anchor: pre_ppl={anc_fb['post_prune']['ppl']:.4f} -> post_ppl={anc_fb['ppl']:.4f}, "
        f"sym_kl={anc_fb['sym_kl']:.5f}, drift={anc_fb['final_hidden_rel_l2']:.5f} ({anc_fb['total_seconds']:.1f}s)",
        flush=True,
    )

    leaderboard = [{
        "id": "anchor", "score": 1.0, "pass": True, "sym_r": 1.0, "drift_r": 1.0,
        "ppl": anc_fb["ppl"], "pre_ppl": anc_fb["post_prune"]["ppl"],
        "flips": 0.0, "sp_range": anc_fb["sparsity_range"],
        "note": "Uniform Wanda + Static Pure-KL (lr=1.5e-5)", "code": BASELINE_ANCHOR_CODE,
        "family_avg_sparsity": anc_fb["family_avg_sparsity"],
        "top5_pre_drift": anc_fb["post_prune"]["top5_drift_blocks"],
        "top5_post_drift": anc_fb["top5_post_drift_blocks"],
    }]
    seen_digests = {_ast_digest(BASELINE_ANCHOR_CODE)}
    best_passing_score = 1.0

    # 2. Pre-evaluate inherited winning policy from previous generation (if any)
    inh_ctx = select_context(history)
    if inh_ctx and inh_ctx.get("parent") is not None:
        inh_code = inh_ctx["parent"]["code"].strip() + "\n"
        if _ast_digest(inh_code) not in seen_digests:
            seen_digests.add(_ast_digest(inh_code))
            print(f"[Gen {gen}] Pre-evaluating inherited policy ({inh_ctx['parent']['id']})...", flush=True)
            try:
                inh_fb = ev.evaluate_candidate(inh_code, cand_id="inherited", best_score_so_far=best_passing_score)
                inh_fb.pop("_full_drift_report", None)
                if inh_fb["guardrail_pass"] and inh_fb["score_vs_anchor"] < best_passing_score:
                    best_passing_score = inh_fb["score_vs_anchor"]
                leaderboard.append({
                    "id": "inherited", "score": inh_fb["score_vs_anchor"], "pass": inh_fb["guardrail_pass"],
                    "sym_r": inh_fb["sym_kl_ratio"], "drift_r": inh_fb["hidden_drift_ratio"],
                    "ppl": inh_fb["ppl"], "pre_ppl": inh_fb["post_prune"]["ppl"],
                    "flips": inh_fb["recovery"]["net_mask_flip_pct"], "sp_range": inh_fb["sparsity_range"],
                    "note": f"Inherited {inh_ctx['parent']['id']}", "code": inh_code,
                    "family_avg_sparsity": inh_fb["family_avg_sparsity"],
                    "top5_pre_drift": inh_fb["post_prune"]["top5_drift_blocks"],
                    "top5_post_drift": inh_fb["top5_post_drift_blocks"],
                })
                print(
                    f"[Gen {gen}] Inherited ({inh_ctx['parent']['id']}): score={inh_fb['score_vs_anchor']:.5f} "
                    f"pass={inh_fb['guardrail_pass']} ppl={inh_fb['ppl']:.4f} flips={inh_fb['recovery']['net_mask_flip_pct']}%",
                    flush=True,
                )
            except Exception as exc:
                print(f"[Gen {gen}] Inherited eval failed: {exc}", flush=True)

    lessons = list((inh_ctx or {}).get("lessons") or [])
    trials = []
    total_rounds = len(MODULAR_PHASES)
    stats = {"sampled": 0, "valid": 0, "rejected": 0, "dups": 0}
    sample_log = out_dir / "samples.jsonl"

    with sample_log.open("w", encoding="utf-8") as logf:
        for r_idx, phase in enumerate(MODULAR_PHASES, start=1):
            passing = [x for x in leaderboard if x["pass"]]
            best_entry = min(passing, key=lambda x: x["score"])
            target_fns = phase["target_fns"]
            print(f"\n[Gen {gen} Round {r_idx}/{total_rounds} — {phase['name']}] Sampling K={samples_per_round} from M_{gen-1} (best={best_entry['id']} score={best_entry['score']:.5f})...", flush=True)

            valid_batch = []
            batch_digests = set()
            max_att = samples_per_round
            k = 0
            while k < max_att:
                prompt_text = _format_modular_prompt(
                    gen=gen, parent_pct=parent_pct, target_pct=target_pct, bounds=bounds, total_steps=total_steps,
                    anchor=ev.anchor, best_entry=best_entry,
                    leaderboard=sorted(leaderboard, key=lambda x: (not x["pass"], x["score"]))[:6],
                    lessons=lessons, phase=phase, round_idx=r_idx, total_rounds=total_rounds,
                )
                seed = 8000 + gen * 1000 + r_idx * 100 + k
                t0 = perf_counter()
                raw_text, n_toks = _sample_one(
                    model, tokenizer, prompt_text, temperature=temperature, top_p=0.9,
                    max_thinking_tokens=448, max_new_tokens=1024, seed=seed,
                )
                stats["sampled"] += 1
                gen_s = round(perf_counter() - t0, 2)
                rec = {"round": r_idx, "phase": phase["name"], "sample": k + 1, "seed": seed, "tokens": n_toks, "gen_s": gen_s}
                extracted_patch = None
                try:
                    patch_code, hyp = _extract_patch_and_hypothesis(raw_text, target_fns)
                    extracted_patch = patch_code
                    merged_code = _merge_policy_patch(best_entry["code"], patch_code, target_fns)
                    dg = _ast_digest(merged_code)
                    if dg in seen_digests or dg in batch_digests:
                        stats["dups"] += 1
                        rec.update(status="duplicate")
                        print(f"  sample {k+1}/{max_att}: DUPLICATE ({gen_s}s)", flush=True)
                    else:
                        dinfo = ev.dry_run_verify(merged_code, sample_drift_report)
                        stats["valid"] += 1
                        batch_digests.add(dg)
                        valid_batch.append({"code": merged_code, "hypothesis": hyp, "digest": dg, "dry": dinfo})
                        rec.update(status="dry_pass", hypothesis=hyp, dry=dinfo)
                        print(f"  sample {k+1}/{max_att}: DRY PASS ({gen_s}s, {dinfo}) | {hyp[:72]}", flush=True)
                except Exception as exc:
                    err1 = str(exc)[:220]
                    print(f"  sample {k+1}/{max_att}: DRY REJECT ({gen_s}s): {err1[:110]}", flush=True)
                    repaired = False
                    if extracted_patch is not None:
                        t_d = perf_counter()
                        try:
                            raw2, _ = _self_debug_patch(model, tokenizer, extracted_patch, target_fns, err1, seed + 50)
                            patch2, hyp2 = _extract_patch_and_hypothesis(raw2, target_fns)
                            merged2 = _merge_policy_patch(best_entry["code"], patch2, target_fns)
                            dg2 = _ast_digest(merged2)
                            if dg2 not in seen_digests and dg2 not in batch_digests:
                                dinfo2 = ev.dry_run_verify(merged2, sample_drift_report)
                                stats["valid"] += 1
                                batch_digests.add(dg2)
                                valid_batch.append({"code": merged2, "hypothesis": hyp2, "digest": dg2, "dry": dinfo2})
                                rec.update(status="self_debug_pass", initial_error=err1, hypothesis=hyp2, dry=dinfo2)
                                print(f"    -> SELF-DEBUG PASS ({perf_counter()-t_d:.1f}s, {dinfo2}) | {hyp2[:68]}", flush=True)
                                repaired = True
                            else:
                                stats["dups"] += 1
                                repaired = True
                        except Exception as exc2:
                            rec.update(status="self_debug_reject", initial_error=err1, debug_error=str(exc2)[:200])
                            print(f"    -> SELF-DEBUG REJECT ({perf_counter()-t_d:.1f}s): {str(exc2)[:105]}", flush=True)
                    if not repaired:
                        stats["rejected"] += 1
                        if "status" not in rec:
                            rec.update(status="dry_reject", error=err1)
                logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                logf.flush()
                k += 1
                if k == max_att and not valid_batch and max_att < samples_per_round + 2:
                    max_att += 1

            # Pick diverse candidates up to evals_per_round
            chosen = valid_batch[:evals_per_round]
            if len(valid_batch) > evals_per_round:
                rem_c = list(valid_batch)
                first = max(rem_c, key=lambda c: 1.0 - SequenceMatcher(None, c["code"], best_entry["code"]).ratio())
                chosen = [first]
                rem_c.remove(first)
                while len(chosen) < evals_per_round and rem_c:
                    nxt = max(rem_c, key=lambda c: min(1.0 - SequenceMatcher(None, c["code"], ch["code"]).ratio() for ch in chosen))
                    chosen.append(nxt)
                    rem_c.remove(nxt)

            for cand in chosen:
                seen_digests.add(cand["digest"])
                pid = f"v{len(trials) + 1}"
                pdir = out_dir / pid
                pdir.mkdir(exist_ok=True)
                (pdir / "policy.py").write_text(cand["code"], encoding="utf-8", newline="\n")
                print(f"[Gen {gen}] Evaluating {pid} ({phase['name']} | {cand['hypothesis'][:65]})...", flush=True)
                t_rec = {"policy_id": pid, "phase": phase["name"], "based_on": best_entry["id"], "hypothesis": cand["hypothesis"]}
                try:
                    fb = ev.evaluate_candidate(cand["code"], cand_id=pid, best_score_so_far=best_passing_score)
                    fb.pop("_full_drift_report", None)
                    write_json(pdir / "measurement.json", fb)
                    t_rec.update(status="measured", feedback=fb)
                    if fb["guardrail_pass"] and fb["score_vs_anchor"] < best_passing_score:
                        best_passing_score = fb["score_vs_anchor"]
                    leaderboard.append({
                        "id": pid, "score": fb["score_vs_anchor"], "pass": fb["guardrail_pass"],
                        "sym_r": fb["sym_kl_ratio"], "drift_r": fb["hidden_drift_ratio"],
                        "ppl": fb["ppl"], "pre_ppl": fb["post_prune"]["ppl"],
                        "flips": fb["recovery"]["net_mask_flip_pct"], "sp_range": fb["sparsity_range"],
                        "note": cand["hypothesis"], "code": cand["code"],
                        "family_avg_sparsity": fb["family_avg_sparsity"],
                        "top5_pre_drift": fb["post_prune"]["top5_drift_blocks"],
                        "top5_post_drift": fb["top5_post_drift_blocks"],
                    })
                    print(
                        f"  {pid}: score={fb['score_vs_anchor']:.5f} pass={fb['guardrail_pass']} "
                        f"(pre_ppl={fb['post_prune']['ppl']:.3f} -> post_ppl={fb['ppl']:.4f}, "
                        f"sym_r={fb['sym_kl_ratio']:.4f}, drift_r={fb['hidden_drift_ratio']:.4f}, "
                        f"sp={fb['sparsity_range']}, flips={fb['recovery']['net_mask_flip_pct']}%, "
                        f"lr={fb['recovery']['base_lr']}, norms={fb['recovery']['norms_unfrozen']}) "
                        f"time={fb['total_seconds']:.1f}s",
                        flush=True,
                    )
                except Exception as exc:
                    t_rec.update(status="failed", error=str(exc)[:220])
                    print(f"  {pid}: FAILED -> {exc}", flush=True)
                trials.append(t_rec)

    # 3. Deterministic Acceptance Gate + Instant Restore of Cached Winning Weights (zero redundant 64-step rerun!)
    passing_all = [x for x in leaderboard if x["pass"]]
    winner = min(passing_all, key=lambda x: x["score"])
    win_id = winner["id"]
    win_code = winner["code"]
    (out_dir / "winner_policy.py").write_text(win_code, encoding="utf-8", newline="\n")
    snap_id, child_masks = ev.apply_best_snapshot()
    print(f"\n[Gen {gen} Deterministic Gate] Selected `{win_id}` (snapshot=`{snap_id}`, score={winner['score']:.5f}, ppl={winner['ppl']:.4f}, stats={stats})", flush=True)
    if snap_id != win_id:
        raise RuntimeError(f"Snapshot mismatch: expected {win_id}, got {snap_id}")

    scorer = GateMetrics(model, tokenizer, GATE_DIR, ppl_tokens=32768, questions_per_task=256, context_length=512, batch_size=4)
    gate_metrics = scorer.score()
    b_pct = {k: round(v["accuracy"] * 100, 2) for k, v in gate_metrics["benchmarks"].items()}
    print(
        f"[Gen {gen}] CHILD M_{gen} ({target_pct}% RECOVERED) GATE: "
        f"WikiText2 PPL={gate_metrics['wikitext2']['ppl']:.4f}, "
        f"Mean Acc={gate_metrics['mean_accuracy']*100:.2f}%, {b_pct}",
        flush=True,
    )

    summary = {
        "generation": gen,
        "parent_sparsity": ev.context["parent_sparsity"],
        "target_sparsity": target_sparsity,
        "bounds": bounds,
        "total_steps": total_steps,
        "use_selfgen": use_selfgen,
        "anchor": anc_fb,
        "winner_id": win_id,
        "winner_score_vs_anchor": winner["score"],
        "sampling_stats": stats,
        "trials": trials,
        "gate_metrics": gate_metrics,
        "elapsed_seconds": round(perf_counter() - t_gen, 2),
    }
    write_json(out_dir / "summary.json", summary)
    write_json(out_dir / "final_gate_eval.json", {"selected": {"policy_id": win_id, **gate_metrics}})

    lesson = (
        f"At {parent_pct}%->{target_pct}%, `{win_id}` achieved score_vs_anchor={winner['score']:.5f} "
        f"(WikiText2 PPL={gate_metrics['wikitext2']['ppl']:.4f}, Mean Acc={gate_metrics['mean_accuracy']*100:.2f}%, "
        f"sp={winner.get('sp_range')}, flips={winner.get('flips', 0)}%): {winner['note'][:130]}"
    )
    updated_hist = append_generation(
        history, gen=gen, editor="sparse", editor_sparsity=ev.context["parent_sparsity"],
        winner={
            "id": f"modsw_g{gen}_{win_id}", "based_on": "anchor" if win_id == "anchor" else "selfwrite",
            "summary": winner["note"][:240], "code": win_code,
            "metrics": {"score_vs_anchor": winner["score"], "gate_wikitext2_ppl": gate_metrics["wikitext2"]["ppl"], "gate_mean_acc": gate_metrics["mean_accuracy"]},
        },
        alt=None, lesson=lesson,
    )
    save_history(out_dir / "history_updated.json", updated_hist)
    del scorer, ev
    gc.collect()
    torch.cuda.empty_cache()
    return summary, child_masks, updated_hist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--total-steps", type=int, default=64)
    parser.add_argument("--samples-per-round", type=int, default=4)
    parser.add_argument("--evals-per-round", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--no-selfgen", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    cfg50 = read_json(REF50 / "execution_input.json")
    obs_report = read_json(OBS25 / "observe_report.json")
    checkpoint = Path(obs_report["checkpoint"]).resolve(strict=True)
    cal_ids = torch.load(OBS25 / "calibration_input_ids.pt", map_location="cpu", weights_only=True)
    proxy_tokens = torch.load(FEEDBACK_DIR / "proxy_input_ids.pt", map_location="cpu", weights_only=True)
    parent25 = PackedParent(cfg50["parent_mask_manifest"], verify=True)
    module_names = list(cfg50["modules"].keys())

    torch.set_num_threads(4)
    torch.cuda.set_device(args.device)
    print(f"Loading 25%-sparse parent M1 ({checkpoint.name}) onto {args.device}...", flush=True)
    model, tokenizer = _load_model(checkpoint, args.device)
    parent25.apply(model)
    cur_masks = {m: parent25.keep(m).to("cpu") for m in module_names}
    history = {"entries": [], "lessons": []}

    ladder = [
        (2, 0.50, [0.40, 0.60], "gen2_s50"),
        (3, 0.60, [0.48, 0.72], "gen3_s60"),
        (4, 0.70, [0.55, 0.85], "gen4_s70"),
    ]
    chain_summary = {}
    for gen, target_sp, bounds, sub in ladder:
        g_sum, cur_masks, history = run_generation(
            gen=gen, model=model, tokenizer=tokenizer, module_names=module_names,
            parent_masks=cur_masks, target_sparsity=target_sp, bounds=bounds,
            cal_ids=cal_ids, proxy_tokens=proxy_tokens, history=history,
            out_dir=out / sub, device=args.device, total_steps=args.total_steps,
            samples_per_round=args.samples_per_round, evals_per_round=args.evals_per_round,
            temperature=args.temperature, use_selfgen=(not args.no_selfgen),
        )
        chain_summary[sub] = {
            "winner_id": g_sum["winner_id"],
            "winner_score_vs_anchor": g_sum["winner_score_vs_anchor"],
            "wikitext2_ppl": g_sum["gate_metrics"]["wikitext2"]["ppl"],
            "mean_accuracy": g_sum["gate_metrics"]["mean_accuracy"],
            "benchmarks": {k: round(v["accuracy"] * 100, 2) for k, v in g_sum["gate_metrics"]["benchmarks"].items()},
            "elapsed_seconds": g_sum["elapsed_seconds"],
        }
        write_json(out / "chain_summary.json", chain_summary)

    print("\n=== FULL MODULAR SELFWRITE-RSI CHAIN (25% -> 50% -> 60% -> 70%) COMPLETED! ===", flush=True)
    print(json.dumps(chain_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
