"""SelfWrite-style Masked Self-Recovery & Dynamic Topology Rewiring Engine.

Enforces strict physical & scientific invariants:
- Uses ONLY unlabeled calibration windows (up to all 512x512 = 262K C4 tokens, zero QA/WikiText2 leakage).
- Caches Top-128 parent teacher logits (~2.2 GB RAM) and reconstructs smooth finite full-vocab teacher
  logits per microbatch so standard PyTorch `F.kl_div` (fwd/rev/sym), `F.cross_entropy`, temperature
  scaling, and hidden-state alignment all work natively.
- Uses `SRAdafactor` (factored 2nd moments + exact unbiased IEEE-754 stochastic rounding for BF16 weights).
- Supports optional model-authored dynamic zeroed-weight revival (`rewire_schedule`, `rewire_scores`):
  - Enforces strict equal-count swap (revive k dead weights <-> drop k live weights) so exact target
    sparsity is 100% invariant at every step.
  - Restricts revival strictly to `parent_mask & ~mask` (only weights alive in parent M_{t-1}, NEVER dense M_0!).
- Strictly locks pruned positions (`W[~keep_mask] == 0`) after EVERY step and asserts bit-exact sparsity.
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


_GENERIC_SELFGEN_STARTERS = (
    "Explain clearly step by step how ",
    "Compare the key differences between ",
    "Consider a practical everyday scenario where ",
    "Analyze the main cause and effect of ",
    "Describe the underlying mechanism behind ",
    "When solving a difficult problem in science or engineering, ",
    "Walk through the logical reasoning needed to determine ",
    "Summarize the most important principles governing ",
    "What happens physically and logically when ",
    "Provide a clear, structured breakdown of ",
    "In everyday life, people often need to decide how to ",
    "Suppose two systems interact under constraints: ",
    "A common misconception about how things work is that ",
    "To verify whether a conclusion follows from the evidence, ",
    "Think carefully about the sequence of events when ",
    "Evaluate the pros, cons, and trade-offs of ",
)


@torch.inference_mode()
def build_mixed_recovery_sequences(
    model,
    tokenizer,
    cal_ids: torch.Tensor,
    *,
    num_c4: int = 256,
    num_selfgen: int = 256,
    seq_len: int = 512,
    gen_batch_size: int = 32,
    temperature: float = 0.8,
    top_p: float = 0.95,
    seed: int = 42,
) -> torch.Tensor:
    """Build an interleaved 50% C4 + 50% on-policy Self-Generated recovery corpus (ZERO external QA data).

    Half of the self-generated rollouts continue 32-token prefixes from C4; half expand generic
    open-ended reasoning/explanation starters so the parent model M_{t-1} preserves its own
    native reasoning/instruction distribution alongside broad C4 web coverage.
    """
    t0 = perf_counter()
    model.eval()
    device = model.get_input_embeddings().weight.device

    # 1. Collect C4 slices
    c4_chunks = []
    for row in cal_ids:
        for start in range(0, row.numel() - seq_len + 1, seq_len):
            c4_chunks.append(row[start:start + seq_len].clone())
            if len(c4_chunks) >= max(num_c4, num_selfgen):
                break
        if len(c4_chunks) >= max(num_c4, num_selfgen):
            break
    c4_seqs = torch.stack(c4_chunks[:num_c4], dim=0).to(dtype=torch.long)

    if num_selfgen <= 0:
        return c4_seqs

    # 2. Build prompt prefixes (half from C4 32-token prefixes, half from generic starters + C4 topic snippets)
    prev_pad_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    prefix_len = 32
    prompts = []
    half_sg = num_selfgen // 2
    # First half: pure 32-token C4 prefixes (on-policy continuation of C4 topics)
    for i in range(half_sg):
        src = c4_chunks[(num_c4 // 2 + i) % len(c4_chunks)]
        prompts.append(src[:prefix_len].tolist())
    # Second half: generic open-ended starter + 12-token topic seed from C4 (zero benchmark leakage!)
    for i in range(num_selfgen - half_sg):
        starter = _GENERIC_SELFGEN_STARTERS[i % len(_GENERIC_SELFGEN_STARTERS)]
        snippet_ids = c4_chunks[(i * 3 + 7) % len(c4_chunks)][16:28].tolist()
        snippet_txt = tokenizer.decode(snippet_ids, skip_special_tokens=True).strip()
        full_txt = f"{starter}{snippet_txt}"
        ids = tokenizer.encode(full_txt, add_special_tokens=True)
        if len(ids) > prefix_len:
            ids = ids[:prefix_len]
        elif len(ids) < prefix_len:
            ids = [pad_id] * (prefix_len - len(ids)) + ids
        prompts.append(ids)

    prompt_tensor = torch.tensor(prompts, dtype=torch.long)  # [num_selfgen, prefix_len]
    gen_list = []
    gen_rng = torch.Generator(device=device)
    gen_rng.manual_seed(seed)
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    try:
        for i in range(0, num_selfgen, gen_batch_size):
            batch_in = prompt_tensor[i:i + gen_batch_size].to(device)
            attn_mask = (batch_in != pad_id).long()
            # Ensure at least last token attended
            attn_mask[:, -1] = 1
            torch.manual_seed(seed + i)
            out_ids = model.generate(
                input_ids=batch_in,
                attention_mask=attn_mask,
                max_new_tokens=seq_len - prefix_len,
                min_new_tokens=seq_len - prefix_len,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=pad_id,
                use_cache=True,
            )
            # Strip left padding if any and ensure exact seq_len
            for row in out_ids.to("cpu"):
                if row.numel() >= seq_len:
                    gen_list.append(row[-seq_len:].clone())
                else:
                    pad_tail = torch.full((seq_len - row.numel(),), pad_id, dtype=torch.long)
                    gen_list.append(torch.cat([row, pad_tail], dim=0))
            del batch_in, attn_mask, out_ids
    finally:
        tokenizer.padding_side = prev_pad_side
        model.config.use_cache = prev_cache
        if hasattr(model, "model") and hasattr(model.model, "rope_deltas"):
            model.model.rope_deltas = None
        torch.cuda.empty_cache()

    sg_seqs = torch.stack(gen_list, dim=0).to(dtype=torch.long)
    # Guard against accidental multimodal vision special tokens in VLM text-only generation
    bad_special_ids = {
        tid for tid in (
            getattr(tokenizer, "image_token_id", None),
            getattr(tokenizer, "video_token_id", None),
            248054, 248055, 248056, 248057,
        ) if isinstance(tid, int)
    }
    eos_fill = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else pad_id
    for bid in bad_special_ids:
        sg_seqs[sg_seqs == bid] = eos_fill

    # 3. Interleave 1:1 [c4_0, sg_0, c4_1, sg_1, ...] so EVERY microbatch/step sees balanced 50/50 C4 + Self-Gen!
    interleaved = []
    n_pairs = min(c4_seqs.shape[0], sg_seqs.shape[0])
    for i in range(n_pairs):
        interleaved.append(c4_seqs[i])
        interleaved.append(sg_seqs[i])
    if c4_seqs.shape[0] > n_pairs:
        interleaved.extend(c4_seqs[n_pairs:])
    if sg_seqs.shape[0] > n_pairs:
        interleaved.extend(sg_seqs[n_pairs:])
    mixed = torch.stack(interleaved, dim=0)
    print(
        f"[build_mixed_recovery_sequences] Built {mixed.shape[0]}x{mixed.shape[1]} mixed corpus "
        f"({num_c4} C4 + {num_selfgen} on-policy Self-Gen) in {perf_counter()-t0:.1f}s",
        flush=True,
    )
    return mixed


@torch.inference_mode()
def prepare_recovery_cache(
    model,
    cal_ids: torch.Tensor,
    *,
    num_seqs: int = 512,
    seq_len: int = 512,
    top_k: int = 128,
    batch_size: int = 4,
    override_seqs: torch.Tensor | None = None,
) -> dict:
    """Cache Top-K parent teacher logits + final hidden states on unlabeled calibration/mixed slices in CPU RAM."""
    t0 = perf_counter()
    model.eval()
    if hasattr(model, 'model') and hasattr(model.model, 'rope_deltas'):
        model.model.rope_deltas = None
    device = model.get_input_embeddings().weight.device

    if override_seqs is not None:
        seqs = override_seqs[:num_seqs, :seq_len].to(dtype=torch.long).clone()
    else:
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
    """Reconstruct smooth finite full-vocab teacher logits [B, T-1, V] from Top-K."""
    lse = torch.logsumexp(tv, dim=-1, keepdim=True)
    tail_val = lse - 18.0
    full = tail_val.expand(tv.shape[0], tv.shape[1], vocab_size).clone()
    full.scatter_(-1, ti, tv)
    return full


# --- Standard Baselines & Default Entrypoints ---

def default_select_targets(_api, modules, _drift_report) -> dict[str, float]:
    """Uniformly unfreeze all pruned Linear modules with lr_mult=1.0."""
    return {m: 1.0 for m in modules}


def default_ce_loss(logits, _teacher_logits, _hidden, _teacher_hidden, labels) -> torch.Tensor:
    """Standard textbook masked LM recovery: next-token cross-entropy loss."""
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))


def default_kl_loss(logits, teacher_logits, _hidden, _teacher_hidden, _labels) -> torch.Tensor:
    """Pure Forward-KL self-distillation (T=1.0)."""
    log_q = F.log_softmax(logits, dim=-1)
    p = F.softmax(teacher_logits, dim=-1)
    return F.kl_div(log_q, p, reduction="batchmean") / max(1, logits.shape[1])


default_kl_ce_loss = default_kl_loss


def default_recovery_config(_api, _drift_report, _total_steps) -> dict:
    return {"lr": 1.5e-5, "weight_decay": 0.0, "grad_clip": 1.0, "schedule": "cosine", "warmup_frac": 0.1}


def default_rewire_schedule(_api, _drift_report, _total_steps) -> dict:
    """Static mask default: no dynamic rewiring."""
    return {}


def default_rewire_scores(_api, _module, W, _W_parent, grad, _mask, _parent_mask):
    return grad.abs(), W.abs()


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


def _parse_rewire_schedule(raw_sched, total_steps: int) -> dict[int, tuple[float, float]]:
    """Validate and normalize rewire_schedule -> {step_int: (swap_frac, revive_alpha)}."""
    if raw_sched is None:
        return {}
    if not isinstance(raw_sched, dict):
        raise ValueError("rewire_schedule must return a dict mapping step_int -> {'swap_frac': ..., 'revive_alpha': ...}.")
    parsed: dict[int, tuple[float, float]] = {}
    for k, v in raw_sched.items():
        if not isinstance(k, int) or isinstance(k, bool) or not (0 <= k < total_steps):
            raise ValueError(f"rewire_schedule step key {k!r} must be int in [0, {total_steps - 1}].")
        if isinstance(v, (int, float)):
            sf, alpha = float(v), 0.0
        elif isinstance(v, dict):
            sf = float(v.get("swap_frac", 0.0))
            alpha = float(v.get("revive_alpha", 0.0))
        else:
            raise ValueError(f"rewire_schedule[{k}] must be a dict or float.")
        if not math.isfinite(sf) or not (0.0 <= sf <= 0.03):
            raise ValueError(f"rewire_schedule[{k}]['swap_frac'] must be in [0.0, 0.03], got {sf}.")
        if not math.isfinite(alpha) or not (0.0 <= alpha <= 0.25):
            raise ValueError(f"rewire_schedule[{k}]['revive_alpha'] must be in [0.0, 0.25], got {alpha}.")
        if sf > 0.0:
            parsed[k] = (sf, alpha)
    if len(parsed) > 4:
        raise ValueError(f'rewire_schedule allows at most 4 rewire steps to prevent thrashing, got {len(parsed)}.')
    return parsed


def dry_run_recovery_policy(
    policy: dict,
    api,
    modules: list[str],
    drift_report: dict,
    total_steps: int,
    device: torch.device,
) -> dict:
    """<0.5s verification of model-authored recovery + rewiring functions on tiny dummy tensors."""
    sel_fn = policy.get("select_recovery_targets")
    loss_fn = policy.get("compute_recovery_loss")
    cfg_fn = policy.get("recovery_config")
    rw_sched_fn = policy.get("rewire_schedule")
    rw_scores_fn = policy.get("rewire_scores")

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
        raise ValueError("select_recovery_targets froze all parameters.")
    min_active = max(1, len(modules) // 4)
    if active < min_active:
        raise ValueError(
            f"select_recovery_targets left only {active}/{len(modules)} modules active (minimum {min_active}); "
            "key the dict by exact string module names from `modules`."
        )

    cfg = cfg_fn(api, drift_report, total_steps) if cfg_fn else default_recovery_config(api, drift_report, total_steps)
    if not isinstance(cfg, dict):
        raise ValueError("recovery_config must return a dict.")
    lr = float(cfg.get("lr", 1.5e-5))
    if not math.isfinite(lr) or not (1e-6 <= lr <= 2e-4):
        raise ValueError(f"recovery_config['lr'] must be in [1e-6, 2e-4], got {lr}.")
    mean_mult = sum(float(targets.get(m, 0.0)) for m in modules) / max(1, len(modules))
    mean_eff_lr = lr * mean_mult
    if mean_eff_lr < 5e-6:
        raise ValueError(
            f"Mean effective LR ({mean_eff_lr:.2e} = lr {lr:.2e} * mean_mult {mean_mult:.2f}) is too low (<5e-6); "
            "ensure select_recovery_targets keys match exact module name strings in `modules` with reasonable multipliers."
        )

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
                raise ValueError("compute_recovery_loss output does not require grad.")
            loss.backward()
            if logits.grad is None and hidden.grad is None:
                raise ValueError("compute_recovery_loss produced None gradients.")

    sched = _parse_rewire_schedule(rw_sched_fn(api, drift_report, total_steps), total_steps) if rw_sched_fn else {}
    dry_eligible_pct = 0.0
    if rw_scores_fn is not None:
        test_mod = modules[0]
        Wp_d = api.weight(test_mod).to(device=device, dtype=torch.float32)
        rows, cols = Wp_d.shape
        pm_d = api.parent_mask(test_mod).to(device=device, dtype=torch.bool)
        gen_dry = torch.Generator(device=device)
        gen_dry.manual_seed(0)
        # Simulate realistic newly-pruned mask (~50% of parent_mask) and realistic recovery gradient scale (~1e-4)
        m_d = pm_d & (torch.rand(rows, cols, device=device, generator=gen_dry) > 0.5)
        W_d = Wp_d * m_d
        g_d = torch.randn(rows, cols, device=device, dtype=torch.float32, generator=gen_dry) * 1e-4
        res = rw_scores_fn(api, test_mod, W_d, Wp_d, g_d, m_d, pm_d)
        if not isinstance(res, (tuple, list)) or len(res) != 2:
            raise ValueError("rewire_scores must return a 2-tuple (revive_score, drop_score).")
        rs, ds = res
        for label, tens in (("revive_score", rs), ("drop_score", ds)):
            if not isinstance(tens, torch.Tensor) or tuple(tens.shape) != (rows, cols):
                raise ValueError(f"rewire_scores {label} must be Tensor of shape {(rows, cols)}.")
            if bool(torch.isnan(tens).any().item()):
                raise ValueError(f"rewire_scores {label} contains NaN.")
        if sched:
            dead_elig = pm_d & (~m_d)
            n_dead = int(dead_elig.sum().item())
            n_live = int(m_d.sum().item())
            rs_chk = rs.to(device=device, dtype=torch.float32).masked_fill(~dead_elig, -float("inf"))
            ds_chk = ds.to(device=device, dtype=torch.float32).masked_fill(~m_d, float("inf"))
            finite_dead = int(torch.isfinite(rs_chk).sum().item())
            finite_live = int(torch.isfinite(ds_chk).sum().item())
            dry_eligible_pct = round(100.0 * finite_dead / max(1, n_dead), 2)
            if finite_dead < max(1, int(0.001 * n_dead)):
                w_std = float(Wp_d[pm_d].std().item()) if bool(pm_d.any().item()) else 0.0
                raise ValueError(
                    f"rewire_scores marked only {finite_dead}/{n_dead} ({dry_eligible_pct}%) dead weights finite on real "
                    f"weight scale (W_parent std={w_std:.4f}, grad std=1e-4); 0% weights would revive! Avoid hardcoded "
                    "absolute magnitude thresholds — use relative/sign/rank scores instead."
                )
            if finite_live < max(1, int(0.001 * n_live)):
                raise ValueError(f"rewire_scores marked only {finite_live}/{n_live} live weights finite for dropping.")
            del rs_chk, ds_chk
        del W_d, Wp_d, g_d, pm_d, m_d, rs, ds

    return {
        "active_modules": active,
        "norms_mult": float(targets.get("__norms__", 0.0)),
        "lr": lr,
        "mean_eff_lr": round(mean_eff_lr, 8),
        "rewire_steps": len(sched),
        "dry_rewire_elig_pct": dry_eligible_pct,
    }


@torch.no_grad()
def _apply_rewire_step(
    *,
    api,
    trainable_masked: list[tuple[str, torch.nn.Parameter, torch.Tensor]],
    parent_weights: dict[str, torch.Tensor],
    parent_masks: dict[str, torch.Tensor] | None,
    rewire_scores_fn: Callable,
    swap_frac: float,
    revive_alpha: float,
) -> int:
    """Perform exact-sparsity topological swap across all active pruned modules."""
    swapped_total = 0
    for name, p, mask_ref in trainable_masked:
        if p.grad is None:
            continue
        device = p.device
        on_gpu = (mask_ref.device == device)
        mask = mask_ref if on_gpu else mask_ref.to(device=device, dtype=torch.bool)
        pmask = parent_masks[name].to(device=device, dtype=torch.bool) if parent_masks is not None else torch.ones_like(mask)
        dead_eligible = pmask & (~mask)
        n_dead = int(dead_eligible.sum().item())
        n_live = int(mask.sum().item())
        target_k = min(int(round(n_dead * swap_frac)), n_dead, n_live)
        if target_k <= 0:
            continue

        w_f = p.data.float()
        wp_f = parent_weights[name].to(device=device, dtype=torch.float32)
        g_f = p.grad.float()

        r_score, d_score = rewire_scores_fn(api, name, w_f, wp_f, g_f, mask, pmask)
        r_score = r_score.to(device=device, dtype=torch.float32).clone()
        d_score = d_score.to(device=device, dtype=torch.float32).clone()
        if tuple(r_score.shape) != tuple(p.shape) or tuple(d_score.shape) != tuple(p.shape):
            raise ValueError(f"rewire_scores shape mismatch on {name}.")
        if bool(torch.isnan(r_score).any().item()) or bool(torch.isnan(d_score).any().item()):
            raise ValueError(f"rewire_scores produced NaN on {name}.")

        r_score.masked_fill_(~dead_eligible, -float("inf"))
        d_score.masked_fill_(~mask, float("inf"))

        # Allow model to filter out undesirable dead weights by setting them to -inf
        finite_dead = int(torch.isfinite(r_score).sum().item())
        k = min(target_k, finite_dead)
        if k <= 0:
            continue

        rev_flat = torch.topk(r_score.view(-1), k, largest=True, sorted=False).indices
        drop_flat = torch.topk(d_score.view(-1), k, largest=False, sorted=False).indices

        mask_flat = mask.view(-1)
        w_flat = p.data.view(-1)
        mask_flat[drop_flat] = False
        w_flat[drop_flat] = 0.0
        mask_flat[rev_flat] = True
        if revive_alpha > 0.0:
            w_flat[rev_flat] = (revive_alpha * wp_f.view(-1)[rev_flat]).to(dtype=p.data.dtype)
        else:
            w_flat[rev_flat] = 0.0
        if not on_gpu:
            mask_ref.copy_(mask, non_blocking=False)
        swapped_total += k
    return swapped_total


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
    rewire_schedule_fn: Callable | None = None,
    rewire_scores_fn: Callable | None = None,
    parent_weights: dict[str, torch.Tensor] | None = None,
    parent_masks: dict[str, torch.Tensor] | None = None,
    total_steps: int = 32,
    batch_size: int = 2,
    grad_accum: int = 4,
    return_final_masks: bool = False,
) -> dict | tuple[dict, dict[str, torch.Tensor]]:
    """Run strictly zero-mask-locked end-to-end recovery (with optional dynamic rewiring)."""
    t0 = perf_counter()
    device = model.get_input_embeddings().weight.device
    modules = list(keep_masks.keys())
    drift_report = drift_report or {}

    sel_fn = select_fn or default_select_targets
    l_fn = loss_fn or default_ce_loss
    c_fn = config_fn or default_recovery_config
    rw_sched_fn = rewire_schedule_fn or default_rewire_schedule
    rw_scores_fn = rewire_scores_fn or default_rewire_scores

    target_mults = sel_fn(api, tuple(modules), drift_report)
    cfg = c_fn(api, drift_report, total_steps)
    rewire_sched = _parse_rewire_schedule(rw_sched_fn(api, drift_report, total_steps), total_steps)
    if rewire_sched and parent_weights is None:
        raise ValueError("parent_weights must be provided when rewire_schedule is non-empty.")

    base_lr = min(2e-4, max(1e-6, float(cfg.get("lr", 1.5e-5))))
    wd = min(0.1, max(0.0, float(cfg.get("weight_decay", 0.0))))
    grad_clip = min(10.0, max(0.1, float(cfg.get("grad_clip", 1.0))))
    schedule = str(cfg.get("schedule", "cosine"))
    if schedule not in ("cosine", "linear", "constant"):
        schedule = "cosine"
    warmup_frac = min(0.3, max(0.0, float(cfg.get("warmup_frac", 0.1))))

    for p in model.parameters():
        p.requires_grad_(False)

    # Auto-place 6.9 GB bool masks on CPU when free VRAM is tight (<58 GiB) so bs=4 runs safely without OOM
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info(device) if device.type == "cuda" else (0, 0)
    masks_on_gpu = (free_bytes >= 58 * 1024**3)

    param_groups = []
    trainable_masked: list[tuple[str, torch.nn.Parameter, torch.Tensor]] = []
    active_modules = 0
    for name in modules:
        mult = float(target_mults.get(name, 0.0))
        if mult > 0.0:
            p = model.get_submodule(name).weight
            p.requires_grad_(True)
            param_groups.append({"params": [p], "lr": base_lr * mult, "base_lr": base_lr * mult})
            m_t = keep_masks[name].to(device=device, dtype=torch.bool).clone() if masks_on_gpu else keep_masks[name].to(dtype=torch.bool).clone()
            trainable_masked.append((name, p, m_t))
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
    total_swapped = 0
    batch_cursor = 0
    final_masks = {m: keep_masks[m].clone() for m in modules}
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

                # Optional model-authored dynamic topology rewiring BEFORE masking gradients!
                if step in rewire_sched:
                    sf, alpha = rewire_sched[step]
                    total_swapped += _apply_rewire_step(
                        api=api,
                        trainable_masked=trainable_masked,
                        parent_weights=parent_weights,
                        parent_masks=parent_masks,
                        rewire_scores_fn=rw_scores_fn,
                        swap_frac=sf,
                        revive_alpha=alpha,
                    )

                for _name, p, mask in trainable_masked:
                    if p.grad is not None:
                        m_dev = mask if mask.device == p.device else mask.to(device=p.device, dtype=torch.bool)
                        p.grad.mul_(m_dev)

                all_trainable = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
                torch.nn.utils.clip_grad_norm_(all_trainable, grad_clip)
                optimizer.step()

                with torch.no_grad():
                    for _name, p, mask in trainable_masked:
                        m_dev = mask if mask.device == p.device else mask.to(device=p.device, dtype=torch.bool)
                        p.data.mul_(m_dev)

                losses.append(round(step_loss, 5))
                if step >= 8 and losses[0] > 0.0 and step_loss > max(2.5 * losses[0], losses[0] + 5.0):
                    raise RuntimeError(f"Diverging recovery loss at step {step}: {step_loss:.4f} >> start {losses[0]:.4f} (early abort)")
    finally:
        for name, _p, mask in trainable_masked:
            final_masks[name] = mask.to("cpu")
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
    mask_flips = 0
    with torch.no_grad():
        for name in modules:
            w = model.get_submodule(name).weight.data
            mask_cpu = final_masks[name]
            orig_cpu = keep_masks[name]
            mask = mask_cpu.to(device=w.device, dtype=torch.bool)
            if bool((w[~mask] != 0).any().item()):
                raise RuntimeError(f"ZERO-MASK VIOLATION on {name} after masked recovery!")
            if int(mask_cpu.sum().item()) != int(orig_cpu.sum().item()):
                raise RuntimeError(f"SPARSITY COUNT DRIFT on {name} after rewiring!")
            if parent_masks is not None and bool((mask_cpu & (~parent_masks[name])).any().item()):
                raise RuntimeError(f"MONOTONICITY VIOLATION: revived weight outside parent_mask on {name}!")
            total_w += w.numel()
            total_zeros += int((w == 0).sum().item())
            expected_zeros += int((~mask).sum().item())
            mask_flips += int((mask_cpu != orig_cpu).sum().item())

    rec_info = {
        "total_steps": total_steps,
        "grad_accum": grad_accum,
        "tokens_processed": total_steps * grad_accum * batch_size * int(cache["seq_len"]),
        "active_modules": active_modules,
        "norms_unfrozen": len(norm_params),
        "base_lr": base_lr,
        "schedule": schedule,
        "rewire_events": len(rewire_sched),
        "total_swapped_pairs": total_swapped,
        "net_mask_flip_pct": round(100.0 * mask_flips / max(1, total_w), 3),
        "loss_start": losses[0] if losses else None,
        "loss_end": losses[-1] if losses else None,
        "loss_min": min(losses) if losses else None,
        "verified_mask_zeros": expected_zeros,
        "verified_actual_zeros": total_zeros,
        "verified_sparsity": round(total_zeros / max(1, total_w), 6),
        "recovery_seconds": round(perf_counter() - t0, 2),
    }
    if return_final_masks:
        return rec_info, final_masks
    return rec_info
