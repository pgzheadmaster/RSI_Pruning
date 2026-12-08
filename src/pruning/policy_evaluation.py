"""Evaluate a complete policy against its frozen parent on one proxy panel."""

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


@torch.inference_mode()
def proxy_metrics(model, tokens, teacher=None):
    device = model.get_input_embeddings().weight.device
    cache, nll, kl = [], [], []
    for i, row in enumerate(tokens.to(device)):
        labels = row[1:]
        logits = model(input_ids=row[:-1].unsqueeze(0), use_cache=False).logits.squeeze(0)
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
                kl.append((reference.exp() * (reference - logp)).sum(dim=-1).sum(dtype=torch.float64).item())
        if parent is None:
            cache.append(torch.cat(cached))
    count = tokens.shape[0] * (tokens.shape[1] - 1)
    mean_nll, relative_kl = math.fsum(nll) / count, math.fsum(kl) / count
    if not math.isfinite(mean_nll) or not math.isfinite(relative_kl) or relative_kl < -1e-6:
        raise ValueError("Invalid proxy language modeling score.")
    return {"tokens": count, "mean_nll": mean_nll, "ppl": math.exp(mean_nll), "relative_kl": relative_kl}, cache


def _weight_digest(weights):
    digest = new_hash()
    for name, weight in weights.items():
        digest.update(name.encode())
        raw = weight.detach().cpu().contiguous().view(torch.uint8)
        digest.update(memoryview(raw.numpy()).cast("B"))
    return digest.hexdigest()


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


def evaluate_policy(model, parent, tokens, teacher, config, output):
    """Build, apply, score and restore a policy, keeping its artifacts and timings."""
    started = perf_counter()
    config_path = output / "execution_input.json"
    write_json(config_path, config)
    weights = {name: model.get_submodule(name).weight for name in parent.modules}
    original = _weight_digest(weights)
    hashed = perf_counter()
    with (output / "worker.log").open("w", encoding="utf-8") as log:
        process = subprocess.run(
            [sys.executable, "-u", "-m", "pruning.policy_execution", str(config_path), str(output)],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"},
            stdout=log, stderr=subprocess.STDOUT, timeout=1800, check=False,
        )
    if process.returncode:
        raise RuntimeError(f"The policy CPU worker failed. See {output / 'worker.log'}.")
    built = perf_counter()
    execution = read_json(output / "execution.json")
    mask = PackedParent(Path(execution["mask_manifest"]), verify=True)
    if execution["parent_mask_sha256"] != parent.digest or execution["mask_sha256"] != mask.digest:
        raise ValueError("Policy execution manifests differ from the measured parent or mask.")
    _check_child(mask, parent, config["target_pruned"])
    verified = perf_counter()

    with temporary_masks(weights, mask, parent=parent):
        torch.cuda.synchronize()
        applied = perf_counter()
        scores, _ = proxy_metrics(model, tokens, teacher)
        scored = perf_counter()
    torch.cuda.synchronize()
    restored = perf_counter()
    restored_digest = _weight_digest(weights)
    if restored_digest != original:
        raise RuntimeError("Temporary pruning did not restore the exact parent weights.")
    finished = perf_counter()
    return {
        "execution": execution, "scores": scores,
        "parent_weight_sha256_before": original, "parent_weight_sha256_after": restored_digest,
        "parent_restored": True,
        "seconds": {"build_policy_mask": built - hashed, "verify_mask": verified - built,
                    "apply": applied - verified, "forward_kl_ppl": scored - applied, "restore": restored - scored,
                    "verify_parent_state": hashed - started + finished - restored, "total": finished - started},
    }
