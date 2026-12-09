"""Stateless Best-of-K Test-Time Sampling + Static Pre-Filter + Deterministic Acceptance Gate.

Designed for high-sparsity Recursive Self-Improvement (RSI): as the sparse self-editor M_t
loses single-pass cognitive fidelity, it compensates purely with cheap stochastic test-time
sampling from M_t itself (zero external dense teacher), filtered by a fast CPU static/dry-run
verifier and an external deterministic acceptance gate.
"""

from __future__ import annotations

import ast
import builtins
from difflib import SequenceMatcher
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from time import perf_counter
from types import SimpleNamespace

import torch

from diagnosis.policy_ops import _OPS
from diagnosis.validator import _BUILTINS, _compile_program


_CODE_FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_HYP_LINE = re.compile(r"^\s*(?:HYPOTHESIS|INTENT|SUMMARY)\s*:\s*(.+)$", re.MULTILINE | re.IGNORECASE)

# Generic search-axis hints (zero domain answers leaked — purely structural exploration axes)
_AXIS_HINTS = (
    "Focus this candidate on `allocate_sparsity`: vary the sensitivity signal, scaling strength, rank vs zscore mapping, or block/component weights based on the drift diagnostics.",
    "Focus this candidate on `score_weights`: move beyond plain |W|*input_l2 by exploring relative importance, row/column normalization, or alternative input/output channel statistics (keep rowwise grouping).",
    "Focus this candidate on JOINTLY improving both `score_weights` and `allocate_sparsity` to lower BOTH sym_kl and hidden_drift below Uniform Wanda (1.0000).",
    "Propose a bold structural departure from the current best policy to escape local optima while respecting all bounds and guardrails.",
)


def _extract_code_and_hypothesis(raw_text: str) -> tuple[str, str]:
    """Extract the Python policy code block and 1-line hypothesis from a model generation."""
    _, sep, after = raw_text.partition("</think>")
    body = after.strip() if sep else raw_text.strip()

    hyp_match = _HYP_LINE.search(body) or _HYP_LINE.search(raw_text)
    hypothesis = hyp_match.group(1).strip()[:160] if hyp_match else ""

    fences = _CODE_FENCE.findall(body)
    code = ""
    for block in reversed(fences):
        if "def score_weights" in block and "def allocate_sparsity" in block:
            code = block.strip()
            break
    if not code and fences:
        code = fences[-1].strip()
    if not code and "def score_weights" in body:
        idx = body.find("def score_weights")
        code = body[idx:].strip()
        if "```" in code:
            code = code.split("```", 1)[0].strip()
    if not code:
        raise ValueError("No Python policy code block containing score_weights/allocate_sparsity found.")
    if not hypothesis:
        # Fallback to first comment line inside code or first short prose line
        for line in body.splitlines():
            s = line.strip()
            if s and not s.startswith("```") and not s.startswith("def "):
                hypothesis = s[:140]
                break
    return code + "\n", hypothesis or "stochastic candidate"


def _ast_digest(source: str) -> str:
    """Whitespace- and comment-insensitive AST hash for structural deduplication."""
    tree = ast.parse(source)
    return sha256(ast.dump(tree, include_attributes=False).encode("utf-8")).hexdigest()


class _DryRunAPI:
    """Zero-GPU-cost sandbox API for <30ms verification of sampled candidate policies."""

    def __init__(self, target, observed, parent, config):
        self._target = target
        self._observed = observed
        self._parent = parent
        self._config = config
        self._modules = config["modules"]
        self._context = config["context"]
        self._struct_cache = {}
        self._device = target.get_input_embeddings().weight.device

    def context(self):
        return dict(self._context)

    def structure(self, module: str):
        cached = self._struct_cache.get(module)
        if cached is not None:
            return cached
        row = self._observed.rows[module]
        extra = dict(self._observed.extra_stats.get(module, {}))
        if "module_family" in extra and "component" in extra and "." not in str(extra["component"]):
            extra["short_component"] = extra["component"]
            extra["component"] = f"{extra['module_family']}.{extra['component']}"
        out = {
            **row,
            **self._modules[module],
            **extra,
            "input_l2": self._observed.norms[module]["input"],
            "output_l2": self._observed.norms[module]["output"],
        }
        self._struct_cache[module] = out
        return out

    def weight(self, module: str):
        return self._target.get_submodule(module).weight.detach().to("cpu")

    def parent_mask(self, module: str):
        if self._parent is None:
            return torch.ones(self._target.get_submodule(module).weight.shape, dtype=torch.bool)
        return self._parent.keep(module).to("cpu")


def _dry_run_verify(source: str, dry_api: _DryRunAPI, test_modules: list[str], all_modules: list[str], target_sparsity: float) -> dict:
    """Compile and dry-run candidate policy on CPU (<30ms) before spending any GPU evaluation."""
    if len(source) > 20_000:
        raise ValueError("Policy exceeds 20,000 character limit.")
    compiled = _compile_program(source, "policy", policy=True)
    ns = {
        "__builtins__": {k: getattr(builtins, k) for k in _BUILTINS},
        "torch": torch,
        "math": math,
        "ops": SimpleNamespace(**_OPS),
    }
    exec(compiled, ns)

    with torch.no_grad():
        rates = ns["allocate_sparsity"](dry_api, list(all_modules), float(target_sparsity))
        if not isinstance(rates, dict) or set(rates.keys()) != set(all_modules):
            raise ValueError("allocate_sparsity must return a dict covering all observed modules.")
        vals = []
        for m, v in rates.items():
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite sparsity returned for {m}.")
            vals.append(fv)

        for m in test_modules:
            w = dry_api.weight(m)
            scores = ns["score_weights"](dry_api, m)
            if not isinstance(scores, torch.Tensor) or tuple(scores.shape) != tuple(w.shape):
                raise ValueError(f"score_weights({m}) must return Tensor of shape {tuple(w.shape)}.")
            if not bool(torch.isfinite(scores).all()):
                raise ValueError(f"score_weights({m}) contains NaN or Inf.")
            g = ns["get_grouping"](dry_api, m)
            if isinstance(g, str):
                if g not in ("rowwise", "columnwise", "global"):
                    raise ValueError(f"Unsupported grouping string {g!r}.")
            elif not isinstance(g, (list, tuple)):
                raise ValueError("get_grouping must return 'rowwise', 'columnwise', 'global', or a valid group spec.")

    return {"min_rate": round(min(vals), 4), "max_rate": round(max(vals), 4)}


def _format_module_overview(observed) -> str:
    """Pre-compute a compact ~15-line module summary so sparse M_t never wastes turns on inspect."""
    summ = observed.summarize_all_modules(sort_by="wanda_50_recon_rel_err", top_k=3)
    lines = ["Module Overview (all 248 linears, sorted by wanda_50_recon_rel_err):"]
    lines.append("  By family:")
    for fam, d in summ["by_family"].items():
        lines.append(
            f"    {fam:12s} (n={d['count']:3d}, w_share={d['weight_share']:.3f}): "
            f"recon_err={d['avg_wanda50_recon_err']:.4f}, outlier_5x={d['avg_outlier_5x']:.5f}, input_cv={d['avg_input_cv']:.3f}"
        )
    lines.append("  By component:")
    for comp, d in summ["by_component"].items():
        lines.append(
            f"    {comp:24s} (n={d['count']:2d}, w_share={d['weight_share']:.3f}): "
            f"recon_err={d['avg_wanda50_recon_err']:.4f}, outlier_5x={d['avg_outlier_5x']:.5f}, input_cv={d['avg_input_cv']:.3f}"
        )
    return "\n".join(lines)


def _format_round_prompt(
    *,
    overview_text: str,
    config: dict,
    anchor: dict,
    best_entry: dict,
    inspiration_entry: dict | None,
    lessons: list[str],
    leaderboard: list[dict],
    axis_hint: str,
    round_idx: int,
    total_rounds: int,
) -> str:
    low, high = config["bounds"]
    target_pct = int(round(config["context"]["target_sparsity"] * 100))
    parent_pct = int(round(config["context"]["parent_sparsity"] * 100))

    lb_lines = []
    for row in leaderboard:
        tag = " [BEST]" if row["id"] == best_entry["id"] else ""
        lb_lines.append(
            f"  - {row['id']:10s}: score={row['score']:.5f} pass={str(row['pass']):5s} "
            f"sym_r={row['sym_r']:.4f} drift_r={row['drift_r']:.4f} ppl={row['ppl']:.4f} | {row['note'][:75]}{tag}"
        )
    lb_text = "\n".join(lb_lines)

    drift_text = ""
    top_blocks = best_entry.get("top3_drift_blocks") or []
    if top_blocks:
        drift_text = "  Top-3 drift blocks of current best: " + ", ".join(
            f"L{b['block']}({b['layer_type'][:3]}, sp={b['avg_sparsity']:.3f}, dL2=+{b['delta_rel_l2_drift']:.4f})"
            for b in top_blocks
        )
    fam_sp = best_entry.get("family_avg_sparsity")
    if fam_sp:
        drift_text += f"\n  Family avg sparsity of current best: {fam_sp}"

    insp_block = ""
    if inspiration_entry and inspiration_entry["code"].strip() != best_entry["code"].strip():
        insp_block = (
            f"\n=== Distinct Inspiration (`{inspiration_entry['id']}`) ===\n"
            f"{inspiration_entry.get('summary', '')}\n"
            f"```python\n{inspiration_entry['code'].strip()}\n```\n"
        )

    lessons_block = ""
    if lessons:
        lessons_block = "\n=== Prior Lessons ===\n" + "\n".join(f"- {l}" for l in lessons[-4:]) + "\n"

    return f"""Round {round_idx}/{total_rounds}: Design a mask-only unstructured pruning policy (`policy.py`) for {parent_pct}%-> {target_pct}% cumulative sparsity on Ornith-1.5-9B (bounds [{low}, {high}]).

=== Objective (LOWER IS BETTER; Uniform Row-wise Wanda = 1.00000) ===
score_vs_wanda = 0.5 * (sym_kl / {anchor['sym_kl']:.5f}) + 0.5 * (hidden_drift / {anchor['final_hidden_rel_l2']:.5f})
Guardrail (must pass ALL 3): ppl_ratio <= 1.015, sym_kl_ratio <= 1.030, hidden_drift_ratio <= 1.010.

=== Current Leaderboard ===
{lb_text}

=== Current Best Policy (`{best_entry['id']}`, score={best_entry['score']:.5f}, pass={best_entry['pass']}) ===
{drift_text}
```python
{best_entry['code'].strip()}
```
{insp_block}{lessons_block}
=== {overview_text} ===

=== Policy API (preloaded: `torch`, `math`, `ops`; NO imports needed, NO print/isinstance/try-except) ===
Required entrypoints:
  `def score_weights(api, module):` -> Tensor[out, in] (higher = keep)
  `def allocate_sparsity(api, modules, target_sparsity):` -> dict[module, float]
  `def get_grouping(api, module):` -> "rowwise" (recommended on sparse parents)
`W = api.weight(module).float()`, `api.parent_mask(module)` (bool keep mask), `info = api.structure(module)`:
  vectors: `input_l2`, `output_l2`, `input_l1`, `input_max`, `input_std`, `weight_row_l1`, `weight_col_l1`
  scalars: `module_family`, `component` (e.g. 'mlp.down_proj'), `block_index` (0..31), `parent_sparsity`,
           `input_cv`, `output_cv`, `wanda_outlier_ratio_5x`, `wanda_outlier_ratio_10x`, `wanda_50_recon_rel_err`, `weight_abs_mean`, `weight_std`
`ops` helpers: `scale_cols`, `scale_rows`, `row_normalize`, `col_normalize`, `zscore_dict`, `rank_dict`,
  `allocate_from_sensitivity(modules, sens, target_sparsity, strength=0.05, lower={low}, upper={high}, use_rank=False)`

=== Exploration Directive for This Sample ===
{axis_hint}

=== Output Format (STRICT) ===
Write one concise line `HYPOTHESIS: <what you changed and why>`, followed by ONE complete ```python ... ``` block implementing all 3 functions. Do NOT call any tools.
"""


def _sample_one(
    model,
    tokenizer,
    prompt_text: str,
    *,
    temperature: float,
    top_p: float,
    max_thinking_tokens: int,
    max_new_tokens: int,
    seed: int,
) -> tuple[str, int]:
    """Generate one stochastic candidate with thinking budget-forcing."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
    device = model.get_input_embeddings().weight.device
    inputs = inputs.to(device)
    prompt_len = inputs["input_ids"].shape[-1]

    eos = getattr(model.generation_config, "eos_token_id", None)
    end_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    end_ids.update((tokenizer.eos_token_id, tokenizer.pad_token_id))
    end_ids.discard(None)

    do_sample = temperature > 0.0
    gen_kwargs = {"do_sample": do_sample, "use_cache": True}
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p)

    first_budget = min(max_thinking_tokens, max_new_tokens) if max_thinking_tokens else max_new_tokens
    with torch.no_grad():
        generated = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            max_new_tokens=first_budget,
            **gen_kwargs,
        )
    new_tokens = generated[0, prompt_len:].tolist()
    raw = tokenizer.decode(new_tokens, skip_special_tokens=False)

    if max_thinking_tokens and len(new_tokens) >= first_budget and (not new_tokens or new_tokens[-1] not in end_ids):
        rem_budget = max(384, max_new_tokens - len(new_tokens))
        if "</think>" not in raw:
            close_ids = tokenizer.encode("\n</think>\n", add_special_tokens=False)
            close_t = torch.tensor([close_ids], dtype=generated.dtype, device=device)
            continued = torch.cat([generated, close_t], dim=1)
        else:
            continued = generated
        with torch.no_grad():
            generated2 = model.generate(
                input_ids=continued,
                attention_mask=torch.ones_like(continued),
                max_new_tokens=rem_budget,
                **gen_kwargs,
            )
        new_tokens = generated2[0, prompt_len:].tolist()
        raw = tokenizer.decode(new_tokens, skip_special_tokens=False)

    return raw, len(new_tokens)


def _select_diverse_subset(candidates: list[dict], count: int, ref_code: str) -> list[dict]:
    """Pick up to `count` structurally diverse valid candidates."""
    if len(candidates) <= count:
        return candidates
    chosen = []
    remaining = list(candidates)
    # First pick: prioritize one that alters score_weights if available, else most different from ref_code
    def _dist(a: str, b: str) -> float:
        return 1.0 - SequenceMatcher(None, a, b).ratio()

    first = max(remaining, key=lambda c: (0.15 if c.get("axis") == 1 else 0.0) + _dist(c["code"], ref_code))
    chosen.append(first)
    remaining.remove(first)
    while len(chosen) < count and remaining:
        nxt = max(
            remaining,
            key=lambda c: min(_dist(c["code"], ch["code"]) for ch in chosen),
        )
        chosen.append(nxt)
        remaining.remove(nxt)
    return chosen


def select_best_deterministic(report: dict, inherited_eval: dict | None) -> dict:
    """Deterministic Acceptance Gate: ALWAYS pick lowest-score guardrail-passing policy (wanda=1.0 floor)."""
    pool = [{
        "policy_id": "wanda",
        "score_vs_wanda": 1.0,
        "guardrail_pass": True,
        "reason": "Deterministic acceptance gate selected Uniform Wanda reference (1.00000) because no candidate passed guardrails with a lower score.",
    }]
    if inherited_eval is not None:
        pool.append({
            "policy_id": "inherited",
            "score_vs_wanda": float(inherited_eval["score_vs_wanda"]),
            "guardrail_pass": bool(inherited_eval["guardrail_pass"]),
            "reason": f"Inherited parent policy ({inherited_eval.get('parent_id', 'parent')}) passed guardrails with score={inherited_eval['score_vs_wanda']:.5f}.",
        })
    for t in report.get("trials", []):
        if t.get("status") == "measured" and t.get("feedback"):
            fb = t["feedback"]
            pool.append({
                "policy_id": t["policy_id"],
                "score_vs_wanda": float(fb["score_vs_wanda"]),
                "guardrail_pass": bool(fb["guardrail_pass"]),
                "reason": (
                    f"{t['policy_id']} (guardrail_pass={fb['guardrail_pass']}, score_vs_wanda={fb['score_vs_wanda']:.5f}) "
                    f"(sym_r={fb['sym_kl_ratio']:.4f}, drift_r={fb['hidden_drift_ratio']:.4f}, ppl={fb['ppl']:.4f}): "
                    f"{t.get('hypothesis', '')[:120]}"
                ),
            })

    passing = [p for p in pool if p["guardrail_pass"]]
    winner = min(passing, key=lambda p: p["score_vs_wanda"])
    raw_best_trial = min(
        [p for p in pool if p["policy_id"] not in ("wanda", "inherited")],
        key=lambda p: p["score_vs_wanda"],
        default=None,
    )
    lesson = (
        f"Best-of-K test-time sampling with deterministic gate selected {winner['policy_id']} "
        f"(score={winner['score_vs_wanda']:.5f}, guardrail_pass=True)."
    )
    if raw_best_trial and raw_best_trial["policy_id"] != winner["policy_id"]:
        lesson += (
            f" Best raw candidate was {raw_best_trial['policy_id']} "
            f"(score={raw_best_trial['score_vs_wanda']:.5f}, pass={raw_best_trial['guardrail_pass']})."
        )
    return {
        "policy_id": winner["policy_id"],
        "reason": winner["reason"],
        "lesson": lesson,
        "deterministic_gate": True,
        "winner_score": winner["score_vs_wanda"],
        "raw_best_trial": raw_best_trial,
    }


def run_best_of_k_session(
    *,
    editor,
    tokenizer,
    target,
    observed,
    parent,
    eval_policy_fn,
    cleanup_fn,
    config: dict,
    source: str,
    anchor: dict,
    inherited_ctx: dict | None,
    inherited_eval: dict | None,
    output: Path,
    report: dict,
    max_trials: int = 6,
    samples_per_round: int = 4,
    evals_per_round: int = 2,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_thinking_tokens: int = 640,
    max_new_tokens: int = 1536,
    base_seed: int = 2026,
) -> dict:
    """Run stateless multi-round Best-of-K sampling + static pre-filter + GPU verification + deterministic gate."""
    logs_dir = output / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    sample_log = logs_dir / "best_of_k_samples.jsonl"

    all_modules = list(config["modules"].keys())
    target_sparsity = float(config["context"]["target_sparsity"])
    # Pick 2 representative modules (1 attention, 1 mlp) for <30ms CPU dry-run
    test_modules = []
    for fam in (".linear_attn.", ".mlp."):
        for m in all_modules:
            if fam in m:
                test_modules.append(m)
                break
    if not test_modules:
        test_modules = all_modules[:2]

    dry_api = _DryRunAPI(target, observed, parent, config)
    overview_text = _format_module_overview(observed)

    # Seed seen AST digests with wanda and inherited
    seen_digests = {_ast_digest(source)}
    leaderboard = [{
        "id": "wanda",
        "score": 1.0,
        "pass": True,
        "sym_r": 1.0,
        "drift_r": 1.0,
        "ppl": float(anchor["ppl"]),
        "note": "Uniform rowwise Wanda reference anchor",
        "code": source,
    }]

    if inherited_ctx and inherited_ctx.get("parent") is not None and inherited_eval is not None:
        inh_code = inherited_ctx["parent"]["code"].strip() + "\n"
        seen_digests.add(_ast_digest(inh_code))
        leaderboard.append({
            "id": "inherited",
            "score": float(inherited_eval["score_vs_wanda"]),
            "pass": bool(inherited_eval["guardrail_pass"]),
            "sym_r": float(inherited_eval["sym_kl_ratio"]),
            "drift_r": float(inherited_eval["hidden_drift_ratio"]),
            "ppl": float(inherited_eval["ppl"]),
            "note": f"Unmodified parent {inherited_ctx['parent']['id']}",
            "code": inh_code,
            "top3_drift_blocks": inherited_eval.get("top3_drift_blocks"),
            "family_avg_sparsity": inherited_eval.get("family_avg_sparsity"),
        })

    insp_entry = None
    if inherited_ctx and inherited_ctx.get("inspiration") is not None:
        insp = inherited_ctx["inspiration"]
        insp_entry = {"id": insp["id"], "summary": insp.get("summary", ""), "code": insp["code"]}
    else:
        insp_entry = {"id": "wanda", "summary": "Uniform rowwise Wanda baseline.", "code": source}

    lessons = list((inherited_ctx or {}).get("lessons") or [])
    total_rounds = math.ceil(max_trials / max(1, evals_per_round))
    total_sampled = 0
    total_static_valid = 0
    total_static_rejected = 0
    total_dup_skipped = 0

    with sample_log.open("w", encoding="utf-8") as logf:
        for round_idx in range(1, total_rounds + 1):
            remaining_gpu = max_trials - len(report["trials"])
            if remaining_gpu <= 0:
                break
            quota = min(evals_per_round, remaining_gpu)

            # Current best: prefer passing lowest score; if tie/none, lowest score overall
            passing_lb = [r for r in leaderboard if r["pass"]]
            best_entry = min(passing_lb, key=lambda r: r["score"]) if passing_lb else min(leaderboard, key=lambda r: r["score"])
            # For Round 1, if inherited failed guardrail (e.g. 60%), show inherited as inspiration so M_t sees BOTH wanda (best) and inherited!
            round_insp = insp_entry
            if best_entry["id"] == "wanda":
                inh_row = next((r for r in leaderboard if r["id"] == "inherited"), None)
                if inh_row is not None:
                    round_insp = {"id": "inherited", "summary": f"Previous-gen policy (score={inh_row['score']:.4f} on this target; needs adaptation).", "code": inh_row["code"]}

            print(
                f"\n[Best-of-K Round {round_idx}/{total_rounds}] Sampling K={samples_per_round} candidates "
                f"(best={best_entry['id']} score={best_entry['score']:.5f}, gpu_quota={quota})...",
                flush=True,
            )

            valid_batch = []
            batch_digests = set()
            t_samp0 = perf_counter()

            # Allow up to samples_per_round + 2 retries if all fail static check
            max_attempts = samples_per_round
            k = 0
            while k < max_attempts:
                axis_idx = k % len(_AXIS_HINTS)
                prompt_text = _format_round_prompt(
                    overview_text=overview_text,
                    config=config,
                    anchor=anchor,
                    best_entry=best_entry,
                    inspiration_entry=round_insp,
                    lessons=lessons,
                    leaderboard=sorted(leaderboard, key=lambda r: (not r["pass"], r["score"]))[:6],
                    axis_hint=_AXIS_HINTS[axis_idx],
                    round_idx=round_idx,
                    total_rounds=total_rounds,
                )
                seed = base_seed + round_idx * 100 + k
                t0 = perf_counter()
                raw_text, n_toks = _sample_one(
                    editor, tokenizer, prompt_text,
                    temperature=temperature, top_p=top_p,
                    max_thinking_tokens=max_thinking_tokens, max_new_tokens=max_new_tokens,
                    seed=seed,
                )
                total_sampled += 1
                gen_s = round(perf_counter() - t0, 2)

                rec = {"round": round_idx, "sample": k + 1, "axis": axis_idx, "seed": seed, "tokens": n_toks, "gen_s": gen_s}
                try:
                    code, hyp = _extract_code_and_hypothesis(raw_text)
                    digest = _ast_digest(code)
                    if digest in seen_digests or digest in batch_digests:
                        total_dup_skipped += 1
                        rec.update(status="duplicate", hypothesis=hyp)
                        print(f"  sample {k+1}/{max_attempts}: DUPLICATE skipped ({gen_s}s, {n_toks} tok)", flush=True)
                    else:
                        dry_info = _dry_run_verify(code, dry_api, test_modules, all_modules, target_sparsity)
                        total_static_valid += 1
                        batch_digests.add(digest)
                        cand = {"code": code, "hypothesis": hyp, "digest": digest, "axis": axis_idx, "dry_info": dry_info}
                        valid_batch.append(cand)
                        rec.update(status="static_pass", hypothesis=hyp, dry_info=dry_info)
                        print(
                            f"  sample {k+1}/{max_attempts}: STATIC PASS ({gen_s}s, {n_toks} tok, sp_range={dry_info}) | {hyp[:70]}",
                            flush=True,
                        )
                except Exception as exc:
                    total_static_rejected += 1
                    rec.update(status="static_reject", error=str(exc)[:240])
                    print(f"  sample {k+1}/{max_attempts}: STATIC REJECT ({gen_s}s): {str(exc)[:110]}", flush=True)

                logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                logf.flush()
                k += 1
                # If we finished K samples and still got 0 valid, allow 2 extra rescue samples
                if k == max_attempts and not valid_batch and max_attempts < samples_per_round + 2:
                    max_attempts += 1

            print(
                f"  Round {round_idx} sampling done in {perf_counter() - t_samp0:.1f}s: "
                f"{len(valid_batch)}/{k} unique valid candidates.",
                flush=True,
            )

            chosen = _select_diverse_subset(valid_batch, quota, best_entry["code"])
            for cand in chosen:
                seen_digests.add(cand["digest"])
                try:
                    fb = eval_policy_fn(
                        code=cand["code"],
                        hypothesis=cand["hypothesis"],
                        based_on=best_entry["id"],
                    )
                    leaderboard.append({
                        "id": fb["policy_id"],
                        "score": float(fb["score_vs_wanda"]),
                        "pass": bool(fb["guardrail_pass"]),
                        "sym_r": float(fb["sym_kl_ratio"]),
                        "drift_r": float(fb["hidden_drift_ratio"]),
                        "ppl": float(fb["ppl"]),
                        "note": cand["hypothesis"],
                        "code": cand["code"],
                        "top3_drift_blocks": fb.get("top3_drift_blocks"),
                        "family_avg_sparsity": fb.get("family_avg_sparsity"),
                    })
                except Exception as exc:
                    print(f"  GPU eval error on candidate: {exc}", flush=True)

    cleanup_fn()
    selection = select_best_deterministic(report, inherited_eval)
    selection["sampling_stats"] = {
        "total_sampled": total_sampled,
        "total_static_valid": total_static_valid,
        "total_static_rejected": total_static_rejected,
        "total_dup_skipped": total_dup_skipped,
        "gpu_evaluated": len([t for t in report["trials"] if t.get("status") == "measured"]),
        "samples_per_round": samples_per_round,
        "evals_per_round": evals_per_round,
        "temperature": temperature,
    }
    print(
        f"\n[Deterministic Acceptance Gate] Selected: {selection['policy_id']} "
        f"(score={selection['winner_score']:.5f}, stats={selection['sampling_stats']})",
        flush=True,
    )
    return selection
