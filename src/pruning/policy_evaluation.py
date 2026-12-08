"""Evaluate a complete policy against its frozen parent on one proxy panel with symmetric-KL, drift & mask-diff diagnostics."""

from __future__ import annotations

from contextlib import ExitStack
from hashlib import sha256 as new_hash
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from .evaluation import temporary_masks
from .live_programs import read_json, write_json
from .packed import PackedParent


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _find_blocks(model):
    """Locate the list of transformer blocks on Ornith / standard CausalLM models."""
    for path in ("model.language_model.layers", "language_model.layers", "model.layers", "layers"):
        obj = model
        ok = True
        for part in path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                ok = False
                break
        if ok and hasattr(obj, "__len__") and len(obj) > 0:
            return path, list(obj)
    return None, []


@torch.inference_mode()
def proxy_metrics(model, tokens, teacher=None, *, drift_windows: int = 4, parent_blocks=None):
    """Compute forward KL, reverse KL, symmetric KL, proxy PPL, and per-block output drift."""
    device = model.get_input_embeddings().weight.device
    _, blocks = _find_blocks(model)
    n_blocks = len(blocks)
    capture_parent_blocks = (teacher is None and parent_blocks is None and drift_windows > 0 and n_blocks > 0)
    measure_drift = (teacher is not None and parent_blocks is not None and drift_windows > 0 and n_blocks > 0)

    captured_blocks = [] if capture_parent_blocks else None
    drift_num = [0.0] * n_blocks
    drift_den = [0.0] * n_blocks
    drift_dot = [0.0] * n_blocks
    drift_cand_sq = [0.0] * n_blocks

    cache, nll, fwd_kl, rev_kl = [], [], [], []
    for i, row in enumerate(tokens.to(device)):
        labels = row[1:]
        use_hooks = (i < drift_windows) and (capture_parent_blocks or measure_drift)
        cur_outputs = [None] * n_blocks if capture_parent_blocks else None

        with ExitStack() as stack:
            if use_hooks:
                for b_idx, block in enumerate(blocks):
                    def make_hook(idx):
                        def hook(_mod, _args, output):
                            h = output[0] if isinstance(output, tuple) else output
                            if capture_parent_blocks:
                                cur_outputs[idx] = h.detach().to(device="cpu", dtype=torch.bfloat16)
                            else:
                                ref_h = parent_blocks[i][idx].to(device=h.device, dtype=torch.float32)
                                cand_h = h.detach().float()
                                diff = cand_h - ref_h
                                drift_num[idx] += float((diff * diff).sum(dtype=torch.float64).item())
                                drift_den[idx] += float((ref_h * ref_h).sum(dtype=torch.float64).item())
                                drift_dot[idx] += float((cand_h * ref_h).sum(dtype=torch.float64).item())
                                drift_cand_sq[idx] += float((cand_h * cand_h).sum(dtype=torch.float64).item())
                        return hook
                    h_reg = block.register_forward_hook(make_hook(b_idx))
                    stack.callback(h_reg.remove)
            logits = model(input_ids=row[:-1].unsqueeze(0), use_cache=False).logits.squeeze(0)

        if capture_parent_blocks and use_hooks:
            captured_blocks.append(cur_outputs)

        parent = None if teacher is None else teacher[i]
        if parent is not None and parent.shape != logits.shape:
            raise ValueError("Parent and candidate vocabulary logits do not match.")
        cached = []
        for start in range(0, labels.numel(), 128):
            stop = start + 128
            logp = logits[start:stop].float().log_softmax(-1)
            nll.append(-logp.gather(1, labels[start:stop, None]).sum(dtype=torch.float64).item())
            if parent is None:
                cached.append(logp.cpu())
            else:
                reference = parent[start:stop].to(device)
                fwd_kl.append((reference.exp() * (reference - logp)).sum(dim=-1).sum(dtype=torch.float64).item())
                rev_kl.append((logp.exp() * (logp - reference)).sum(dim=-1).sum(dtype=torch.float64).item())
        if parent is None:
            cache.append(torch.cat(cached))

    count = tokens.shape[0] * (tokens.shape[1] - 1)
    mean_nll = math.fsum(nll) / count
    relative_kl = math.fsum(fwd_kl) / count
    reverse_kl = math.fsum(rev_kl) / count
    sym_kl = 0.5 * (relative_kl + reverse_kl)
    if not all(math.isfinite(x) for x in (mean_nll, relative_kl, reverse_kl)) or relative_kl < -1e-6 or reverse_kl < -1e-6:
        raise ValueError("Invalid proxy language modeling score.")

    result = {
        "tokens": count,
        "mean_nll": mean_nll,
        "ppl": math.exp(mean_nll),
        "relative_kl": relative_kl,
        "reverse_kl": reverse_kl,
        "sym_kl": sym_kl,
    }
    if measure_drift:
        block_drift = []
        for idx in range(n_blocks):
            rel_l2 = math.sqrt(drift_num[idx] / max(drift_den[idx], 1e-12))
            cos = drift_dot[idx] / max(math.sqrt(drift_den[idx] * drift_cand_sq[idx]), 1e-12)
            block_drift.append({"block": idx, "rel_l2_drift": round(rel_l2, 6), "cos_sim": round(cos, 6)})
        result["block_drift"] = block_drift
        result["final_hidden_rel_l2"] = block_drift[-1]["rel_l2_drift"]
        result["final_hidden_cos"] = block_drift[-1]["cos_sim"]

    if capture_parent_blocks:
        return result, cache, captured_blocks
    return result, cache


def _gpu_weight_digest(weights: dict[str, torch.Tensor]) -> str:
    """Fast bitwise weight digest computed on GPU (~0.15s for 6.9B params vs ~20s CPU SHA256)."""
    digest = new_hash()
    for name, weight in weights.items():
        digest.update(name.encode())
        raw = weight.detach().contiguous().view(torch.uint16).reshape(-1)
        n = raw.numel()
        s1 = int(raw.sum(dtype=torch.int64).item())
        s2 = int(raw[::4].sum(dtype=torch.int64).item())
        s3 = int(raw[1::4].sum(dtype=torch.int64).item())
        raw_sq = (raw.to(torch.int64) * raw.to(torch.int64)).sum(dtype=torch.int64).item()
        digest.update(f"{n}:{s1}:{s2}:{s3}:{int(raw_sq)}".encode())
    return digest.hexdigest()


def compute_mask_diff(mask_a: PackedParent, mask_b: PackedParent, parent: PackedParent | None = None) -> dict:
    """Fast bitwise XOR comparison between two PackedParent masks (~0.3s for 825 MiB)."""
    total_weights = 0
    diff_weights = 0
    newly_union = 0
    newly_inter = 0
    for name, ma in mask_a.modules.items():
        mb = mask_b.modules[name]
        a_bytes = mask_a.bits[ma["offset"]:ma["offset"] + ma["bytes"]]
        b_bytes = mask_b.bits[mb["offset"]:mb["offset"] + mb["bytes"]]
        xor_bytes = np.bitwise_xor(a_bytes, b_bytes)
        diff_weights += int(_POPCOUNT_LUT[xor_bytes].sum())
        w_cnt = ma["shape"][0] * ma["shape"][1]
        total_weights += w_cnt
        if parent is not None:
            mp = parent.modules[name]
            p_bytes = parent.bits[mp["offset"]:mp["offset"] + mp["bytes"]]
            na = np.bitwise_and(p_bytes, np.bitwise_not(a_bytes))
            nb = np.bitwise_and(p_bytes, np.bitwise_not(b_bytes))
            rem_bits = w_cnt % 8
            if rem_bits:
                pad_mask = np.uint8((1 << rem_bits) - 1)
                na = na.copy()
                nb = nb.copy()
                na[-1] &= pad_mask
                nb[-1] &= pad_mask
            newly_union += int(_POPCOUNT_LUT[np.bitwise_or(na, nb)].sum())
            newly_inter += int(_POPCOUNT_LUT[np.bitwise_and(na, nb)].sum())

    out = {"diff_weights": diff_weights, "diff_rate": diff_weights / max(1, total_weights)}
    if parent is not None and newly_union > 0:
        out["newly_pruned_jaccard"] = newly_inter / newly_union
    return out


def _check_child(mask, parent, target):
    if mask.pruned != target or mask.modules.keys() != parent.modules.keys():
        raise ValueError("Policy mask has the wrong scope or global pruning budget.")
    for name, old in parent.modules.items():
        new = mask.modules[name]
        if new["shape"] != old["shape"] or new["bytes"] != old["bytes"] or new["pruned"] < old["pruned"]:
            raise ValueError(f"Policy mask is incompatible with the parent at {name}.")
        a, b, length = old["offset"], new["offset"], old["bytes"]
        if np.any(mask.bits[b:b + length] & ~parent.bits[a:a + length]):
            raise ValueError(f"Policy mask would restore a previously-pruned weight at {name}.")


def evaluate_policy(
    model, parent, tokens, teacher, config, output, *,
    worker_device: str | None = None,
    parent_blocks=None,
    reference_mask: PackedParent | None = None,
    previous_mask: PackedParent | None = None,
):
    """Build, apply, score and restore a policy, keeping its artifacts, drift diagnostics, and timings."""
    started = perf_counter()
    config_path = output / "execution_input.json"
    write_json(config_path, config)
    weights = {name: model.get_submodule(name).weight for name in parent.modules}
    original = _gpu_weight_digest(weights)
    hashed = perf_counter()

    model_device = str(model.get_input_embeddings().weight.device)
    dev_arg = worker_device if worker_device is not None else model_device
    env = {**os.environ, "OMP_NUM_THREADS": "4"}
    if dev_arg == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    with (output / "worker.log").open("w", encoding="utf-8") as log:
        process = subprocess.run(
            [sys.executable, "-u", "-m", "pruning.policy_execution", str(config_path), str(output), dev_arg],
            env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800, check=False,
        )
    if process.returncode:
        raise RuntimeError(f"The policy worker failed. See {output / 'worker.log'}.")
    built = perf_counter()
    execution = read_json(output / "execution.json")
    mask = PackedParent(Path(execution["mask_manifest"]), verify=True)
    if execution["parent_mask_sha256"] != parent.digest or execution["mask_sha256"] != mask.digest:
        raise ValueError("Policy execution manifests differ from the measured parent or mask.")
    _check_child(mask, parent, config["target_pruned"])

    diff_vs_wanda = compute_mask_diff(mask, reference_mask, parent=parent) if reference_mask is not None else None
    diff_vs_prev = compute_mask_diff(mask, previous_mask, parent=parent) if previous_mask is not None else None
    verified = perf_counter()

    with temporary_masks(weights, mask, parent=parent):
        torch.cuda.synchronize()
        applied = perf_counter()
        scores, _ = proxy_metrics(model, tokens, teacher, parent_blocks=parent_blocks)
        scored = perf_counter()
    torch.cuda.synchronize()
    restored = perf_counter()
    restored_digest = _gpu_weight_digest(weights)
    if restored_digest != original:
        raise RuntimeError("Temporary pruning did not restore the exact parent weights.")
    finished = perf_counter()

    return {
        "execution": execution, "scores": scores,
        "diff_vs_wanda": diff_vs_wanda, "diff_vs_prev": diff_vs_prev,
        "parent_weight_digest_before": original, "parent_weight_digest_after": restored_digest,
        "parent_restored": True,
        "seconds": {
            "build_policy_mask": built - hashed,
            "verify_and_diff_mask": verified - built,
            "apply": applied - verified,
            "forward_kl_ppl": scored - applied,
            "restore": restored - scored,
            "verify_parent_state": hashed - started + finished - restored,
            "total": finished - started,
        },
    }
