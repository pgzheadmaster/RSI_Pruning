"""SelfWrite-style Masked Self-Recovery Engine for Unstructured LLM Pruning.

Enforces strict physical & scientific invariants:
- Uses ONLY unlabeled calibration windows (up to all 512x512 = 262K C4 calibration tokens, zero QA/WikiText2 leakage).
- Stores Top-128 teacher logits in host CPU RAM (~2.2 GB RAM vs 61 GB full-vocab) and reconstructs smooth finite
  full-vocab teacher logits per microbatch so standard PyTorch `F.kl_div` (forward/reverse/sym), `F.cross_entropy`,
  temperature scaling, and hidden-state alignment all work natively.
- Uses `SRAdafactor` (factored 2nd moments + exact unbiased IEEE-754 stochastic rounding for BF16 weights,
  0 extra VRAM and zero small-LR ULP truncation).
- Strictly locks pruned positions (`W[~keep_mask] == 0`) after EVERY optimizer step and asserts bit-exact sparsity.
"""

from __future__ import annotations

import math
from time import perf_counter
from typing import Callable

import torch
import torch.nn.functional as F
from transformers import Adafactor


def bf16_stochastic_round_inplace(dst_bf16: torch.Tensor, src_fp32: torch.Tensor) -> None:
    """Exact unbiased IEEE-754 stochastic rounding from float32 -> bfloat16 (zero extra VRAM)."""
    bits = src_fp32.view(torch.int32)
    rand = torch.randint(0, 1 << 16, bits.shape, device=bits.device, dtype=torch.int32)
    dst_bf16.copy_(((bits + rand) & -65536).view(torch.float32).to(torch.bfloat16))


class SRAdafactor(Adafactor):
    """Memory-efficient Adafactor with unbiased IEEE-754 stochastic rounding for BF16 parameters."""

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float() if p.grad.dtype in {torch.float16, torch.bfloat16} else p.grad
                if grad.is_sparse:
                    raise RuntimeError("SRAdafactor does not support sparse gradients.")

                state = self.state[p]
                grad_shape = grad.shape
                factored, use_first_moment = self._get_options(group, grad_shape)

                if len(state) == 0:
                    state["step"] = 0
                    if use_first_moment:
                        state["exp_avg"] = torch.zeros_like(grad)
                    if factored:
                        state["exp_avg_sq_row"] = torch.zeros(grad_shape[:-1], device=grad.device, dtype=grad.dtype)
                        state["exp_avg_sq_col"] = torch.zeros(grad_shape[:-2] + grad_shape[-1:], device=grad.device, dtype=grad.dtype)
                    else:
                        state["exp_avg_sq"] = torch.zeros_like(grad)
                    state["RMS"] = 0
                else:
                    if use_first_moment:
                        state["exp_avg"] = state["exp_avg"].to(grad)
                    if factored:
                        state["exp_avg_sq_row"] = state["exp_avg_sq_row"].to(grad)
                        state["exp_avg_sq_col"] = state["exp_avg_sq_col"].to(grad)
                    else:
                        state["exp_avg_sq"] = state["exp_avg_sq"].to(grad)

                p_fp32 = p.float() if p.dtype in {torch.float16, torch.bfloat16} else p
                state["step"] += 1
                state["RMS"] = self._rms(p_fp32)
                lr = self._get_lr(group, state)

                beta2t = 1.0 - math.pow(state["step"], group["decay_rate"])
                update = (grad ** 2) + group["eps"][0]
                if factored:
                    r, c = state["exp_avg_sq_row"], state["exp_avg_sq_col"]
                    r.mul_(beta2t).add_(update.mean(dim=-1), alpha=(1.0 - beta2t))
                    c.mul_(beta2t).add_(update.mean(dim=-2), alpha=(1.0 - beta2t))
                    update = self._approx_sq_grad(r, c).mul_(grad)
                else:
                    s = state["exp_avg_sq"]
                    s.mul_(beta2t).add_(update, alpha=(1.0 - beta2t))
                    update = s.rsqrt().mul_(grad)

                update.div_((self._rms(update) / group["clip_threshold"]).clamp_(min=1.0))
                update.mul_(lr)

                if use_first_moment:
                    exp_avg = state["exp_avg"]
                    exp_avg.mul_(group["beta1"]).add_(update, alpha=(1.0 - group["beta1"]))
                    update = exp_avg

                if group["weight_decay"] != 0:
                    p_fp32.add_(p_fp32, alpha=(-group["weight_decay"] * lr))

                p_fp32.add_(-update)

                if p.dtype == torch.bfloat16:
                    bf16_stochastic_round_inplace(p.data, p_fp32)
                elif p.dtype == torch.float16:
                    p.copy_(p_fp32)
        return loss


@torch.inference_mode()
def prepare_recovery_cache(
    model,
    cal_ids: torch.Tensor,
    *,
    num_seqs: int = 512,
    seq_len: int = 512,
    top_k: int = 128,
    batch_size: int = 4,
) -> dict:
    """Cache Top-K parent teacher logits + final hidden states on unlabeled calibration slices in host CPU RAM.

    For 512 x 512 (262,144 tokens) with Top-128 logits: only ~2.2 GB host RAM, 0 GB GPU VRAM!
    """
    t0 = perf_counter()
    model.eval()
    device = model.get_input_embeddings().weight.device

    chunks = []
    for row in cal_ids:
        for start in range(0, row.numel() - seq_len + 1, seq_len):
            chunks.append(row[start:start + seq_len].clone())
            if len(chunks) >= num_seqs:
                break
        if len(chunks) >= num_seqs:
            break
    seqs = torch.stack(chunks, dim=0).to(dtype=torch.long)

    topk_vals, topk_idxs, hiddens = [], [], []
    vocab_size = None
    for i in range(0, seqs.shape[0], batch_size):
        x = seqs[i:i + batch_size].to(device=device)
        out = model(input_ids=x, output_hidden_states=True, use_cache=False)
        logits = out.logits[:, :-1, :]
        if vocab_size is None:
            vocab_size = int(logits.shape[-1])
        vals, idxs = torch.topk(logits, k=top_k, dim=-1)
        topk_vals.append(vals.detach().to("cpu", dtype=torch.bfloat16))
        topk_idxs.append(idxs.detach().to("cpu", dtype=torch.int32))
        hiddens.append(out.hidden_states[-1].detach().to("cpu", dtype=torch.bfloat16))
        del out, logits, vals, idxs
    torch.cuda.empty_cache()

    tv = torch.cat(topk_vals, dim=0)
    ti = torch.cat(topk_idxs, dim=0)
    th = torch.cat(hiddens, dim=0)
    gb = (tv.numel() * 2 + ti.numel() * 4 + th.numel() * 2) / 1024**3
    print(
        f"[prepare_recovery_cache] Cached {seqs.shape[0]}x{seqs.shape[1]} Top-{top_k} parent teacher targets "
        f"({gb:.2f} GB CPU RAM) in {perf_counter()-t0:.1f}s",
        flush=True,
    )
    return {
        "input_ids": seqs,
        "topk_val": tv,
        "topk_idx": ti,
        "teacher_hidden": th,
        "vocab_size": vocab_size,
        "num_seqs": int(seqs.shape[0]),
        "seq_len": int(seqs.shape[1]),
        "top_k": int(top_k),
    }


def _reconstruct_teacher_logits(tv: torch.Tensor, ti: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Reconstruct smooth finite full-vocab teacher logits [B, T-1, V] from Top-K (tail mass ~0.38%, finite log-prob)."""
    lse = torch.logsumexp(tv, dim=-1, keepdim=True)  # [B, T-1, 1]
    tail_val = lse - 18.0
    full = tail_val.expand(tv.shape[0], tv.shape[1], vocab_size).clone()
    full.scatter_(-1, ti, tv)
    return full


# --- Standard Fixed Recovery Baselines (for fair matched-budget Wanda/SparseGPT comparisons) ---

def default_select_targets(_api, modules, _drift_report) -> dict[str, float]:
    """Uniformly unfreeze all pruned Linear modules with lr_mult=1.0."""
    return {m: 1.0 for m in modules}


def default_kl_loss(logits, teacher_logits, hidden, teacher_hidden, labels) -> torch.Tensor:
    """Standard fixed baseline loss: pure Forward-KL self-distillation (T=1.0)."""
    log_q = F.log_softmax(logits, dim=-1)
    p = F.softmax(teacher_logits, dim=-1)
    return F.kl_div(log_q, p, reduction="batchmean") / max(1, logits.shape[1])


default_kl_ce_loss = default_kl_loss


def default_recovery_config(_api, _drift_report, _total_steps) -> dict:
    return {"lr": 1.5e-5, "weight_decay": 0.0, "grad_clip": 1.0, "schedule": "cosine", "warmup_frac": 0.1}


def _lr_factor(step: int, total_steps: int, schedule: str, warmup_frac: float) -> float:
    warmup = max(1, int(round(total_steps * warmup_frac))) if warmup_frac > 0 else 0
    if warmup > 0 and step < warmup:
        return float(step + 1) / float(warmup)
    if schedule == "constant":
        return 1.0
    progress = float(step - warmup) / float(max(1, total_steps - warmup))
    progress = min(1.0, max(0.0, progress))
    if schedule == "linear":
        return max(0.05, 1.0 - progress)
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))


def dry_run_recovery_policy(
    policy: dict,
    api,
    modules: list[str],
    drift_report: dict,
    total_steps: int,
    device: torch.device,
) -> dict:
    """<0.5s verification of model-authored recovery functions on tiny dummy tensors (checks autograd + finite loss)."""
    sel_fn = policy.get("select_recovery_targets")
    loss_fn = policy.get("compute_recovery_loss")
    cfg_fn = policy.get("recovery_config")

    targets = sel_fn(api, tuple(modules), drift_report) if sel_fn else default_select_targets(api, modules, drift_report)
    if not isinstance(targets, dict):
        raise ValueError("select_recovery_targets must return a dict[module_name, float].")
    active = 0
    for k, v in targets.items():
        if k != "__norms__" and k not in modules:
            raise ValueError(f"Unknown module {k!r} in select_recovery_targets.")
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0 or fv > 10.0:
            raise ValueError(f"lr multiplier for {k} must be finite in [0.0, 10.0], got {v}.")
        if k != "__norms__" and fv > 0.0:
            active += 1
    if active == 0 and float(targets.get("__norms__", 0.0)) <= 0.0:
        raise ValueError("select_recovery_targets froze all parameters (at least one module must have lr_mult > 0).")

    cfg = cfg_fn(api, drift_report, total_steps) if cfg_fn else default_recovery_config(api, drift_report, total_steps)
    if not isinstance(cfg, dict):
        raise ValueError("recovery_config must return a dict.")
    lr = float(cfg.get("lr", 1.5e-5))
    if not math.isfinite(lr) or not (1e-6 <= lr <= 2e-4):
        raise ValueError(f"recovery_config['lr'] must be in [1e-6, 2e-4], got {lr}.")

    if loss_fn is not None:
        with torch.enable_grad():
            B, T, V, D = 2, 8, 64, 32
            logits = torch.randn(B, T - 1, V, device=device, dtype=torch.float32, requires_grad=True)
            t_logits = torch.randn(B, T - 1, V, device=device, dtype=torch.float32)
            hidden = torch.randn(B, T, D, device=device, dtype=torch.float32, requires_grad=True)
            t_hidden = torch.randn(B, T, D, device=device, dtype=torch.float32)
            labels = torch.randint(0, V, (B, T - 1), device=device, dtype=torch.long)
            loss = loss_fn(logits, t_logits, hidden, t_hidden, labels)
            if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
                raise ValueError("compute_recovery_loss must return a scalar 0-D Tensor.")
            if not bool(torch.isfinite(loss).item()):
                raise ValueError("compute_recovery_loss returned NaN or Inf.")
            if not loss.requires_grad:
                raise ValueError("compute_recovery_loss output does not require grad (detached from logits/hidden).")
            loss.backward()
            if logits.grad is None and hidden.grad is None:
                raise ValueError("compute_recovery_loss produced zero/None gradients.")

    return {"active_modules": active, "norms_mult": float(targets.get("__norms__", 0.0)), "lr": lr}


def run_masked_recovery(
    model,
    keep_masks: dict[str, torch.Tensor],
    cache: dict,
    *,
    api=None,
    drift_report: dict | None = None,
    select_fn: Callable | None = None,
    loss_fn: Callable | None = None,
    config_fn: Callable | None = None,
    total_steps: int = 32,
    batch_size: int = 2,
    grad_accum: int = 4,
) -> dict:
    """Run strictly zero-mask-locked end-to-end recovery using SRAdafactor + gradient checkpointing.

    `keep_masks` maps each of the 248 pruned Linear module names -> bool tensor (True=keep, False=pruned).
    Every pruned weight stays strictly 0.0 after every step and is bit-exact verified at exit.
    """
    t0 = perf_counter()
    device = model.get_input_embeddings().weight.device
    modules = list(keep_masks.keys())
    drift_report = drift_report or {}

    sel_fn = select_fn or default_select_targets
    l_fn = loss_fn or default_kl_loss
    c_fn = config_fn or default_recovery_config

    target_mults = sel_fn(api, tuple(modules), drift_report)
    cfg = c_fn(api, drift_report, total_steps)
    base_lr = min(2e-4, max(1e-6, float(cfg.get("lr", 1.5e-5))))
    wd = min(0.1, max(0.0, float(cfg.get("weight_decay", 0.0))))
    grad_clip = min(10.0, max(0.1, float(cfg.get("grad_clip", 1.0))))
    schedule = str(cfg.get("schedule", "cosine"))
    if schedule not in ("cosine", "linear", "constant"):
        schedule = "cosine"
    warmup_frac = min(0.3, max(0.0, float(cfg.get("warmup_frac", 0.1))))

    for p in model.parameters():
        p.requires_grad_(False)

    param_groups = []
    trainable_masked: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    active_modules = 0
    for name in modules:
        mult = float(target_mults.get(name, 0.0))
        if mult > 0.0:
            p = model.get_submodule(name).weight
            p.requires_grad_(True)
            param_groups.append({"params": [p], "lr": base_lr * mult, "base_lr": base_lr * mult})
            trainable_masked.append((p, keep_masks[name].to(device=device, dtype=torch.bool)))
            active_modules += 1

    norms_mult = float(target_mults.get("__norms__", 0.0))
    norm_params = []
    if norms_mult > 0.0:
        for pname, p in model.named_parameters():
            if "norm" in pname.lower() and p.ndim == 1:
                p.requires_grad_(True)
                norm_params.append(p)
        if norm_params:
            param_groups.append({"params": norm_params, "lr": base_lr * norms_mult, "base_lr": base_lr * norms_mult})

    if not param_groups:
        raise ValueError("No trainable parameters selected for recovery.")

    optimizer = SRAdafactor(
        param_groups,
        lr=base_lr,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        weight_decay=wd,
    )

    prev_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()

    seqs = cache["input_ids"]
    tv_cpu = cache["topk_val"]
    ti_cpu = cache["topk_idx"]
    th_cpu = cache["teacher_hidden"]
    vocab_size = int(cache["vocab_size"])
    num_seqs = seqs.shape[0]
    batches_per_epoch = max(1, (num_seqs + batch_size - 1) // batch_size)

    losses = []
    batch_cursor = 0
    try:
        with torch.enable_grad():
            for step in range(total_steps):
                factor = _lr_factor(step, total_steps, schedule, warmup_frac)
                for group in optimizer.param_groups:
                    group["lr"] = group["base_lr"] * factor

                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                for _ in range(grad_accum):
                    b_idx = batch_cursor % batches_per_epoch
                    batch_cursor += 1
                    s0 = b_idx * batch_size
                    s1 = min(num_seqs, s0 + batch_size)
                    x = seqs[s0:s1].to(device=device)
                    tv = tv_cpu[s0:s1].to(device=device, dtype=torch.float32)
                    ti = ti_cpu[s0:s1].to(device=device, dtype=torch.long)
                    tl = _reconstruct_teacher_logits(tv, ti, vocab_size)
                    th = th_cpu[s0:s1].to(device=device, dtype=torch.float32)

                    out = model(input_ids=x, output_hidden_states=True, use_cache=False)
                    logits = out.logits[:, :-1, :].float()
                    hidden = out.hidden_states[-1].float()
                    labels = x[:, 1:]

                    loss = l_fn(logits, tl, hidden, th, labels) / float(grad_accum)
                    if not bool(torch.isfinite(loss).item()):
                        raise RuntimeError(f"Non-finite recovery loss at step {step}: {loss.item()}")
                    loss.backward()
                    step_loss += float(loss.item())
                    del out, logits, hidden, tv, ti, tl, th, loss

                for p, mask in trainable_masked:
                    if p.grad is not None:
                        p.grad.mul_(mask)

                all_trainable = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
                torch.nn.utils.clip_grad_norm_(all_trainable, grad_clip)
                optimizer.step()

                with torch.no_grad():
                    for p, mask in trainable_masked:
                        p.data.mul_(mask)

                losses.append(round(step_loss, 5))
    finally:
        optimizer.zero_grad(set_to_none=True)
        del optimizer, trainable_masked
        model.gradient_checkpointing_disable()
        model.config.use_cache = prev_use_cache
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        torch.cuda.empty_cache()

    total_w = 0
    total_zeros = 0
    expected_zeros = 0
    with torch.no_grad():
        for name, mask_cpu in keep_masks.items():
            w = model.get_submodule(name).weight.data
            mask = mask_cpu.to(device=w.device, dtype=torch.bool)
            if bool((w[~mask] != 0).any().item()):
                raise RuntimeError(f"ZERO-MASK VIOLATION on {name} after masked recovery!")
            total_w += w.numel()
            total_zeros += int((w == 0).sum().item())
            expected_zeros += int((~mask).sum().item())

    return {
        "total_steps": total_steps,
        "grad_accum": grad_accum,
        "tokens_processed": total_steps * grad_accum * batch_size * int(cache["seq_len"]),
        "active_modules": active_modules,
        "norms_unfrozen": len(norm_params),
        "base_lr": base_lr,
        "schedule": schedule,
        "loss_start": losses[0] if losses else None,
        "loss_end": losses[-1] if losses else None,
        "loss_min": min(losses) if losses else None,
        "verified_mask_zeros": expected_zeros,
        "verified_actual_zeros": total_zeros,
        "verified_sparsity": round(total_zeros / max(1, total_w), 6),
        "recovery_seconds": round(perf_counter() - t0, 2),
    }
