"""Sequential per-block unstructured Wanda and SparseGPT for the text backbone.

References: https://arxiv.org/abs/2306.11695 and
https://proceedings.mlr.press/v202/frantar23a.html. The calibration replay uses
each preceding pruned block, as in the reference runners. Uniform budgets are
rounded to an exact integer at the global, module, and selection-group levels.
"""

from __future__ import annotations

from contextlib import ExitStack
from decimal import Decimal
from math import isfinite
from time import perf_counter

import torch
from torch import nn

from observe.structure import _text_blocks


class _CapturedBlockInputs(Exception):
    """Stop the native forward as soon as it has supplied every block geometry."""


def _block_type(block):
    return getattr(block, "layer_type", type(block))


def _replay_arguments(model, blocks, ids):
    """Capture the model's own RoPE and mask arguments for equal-length text windows."""
    representatives = {}
    for block in blocks:
        representatives.setdefault(_block_type(block), block)
    arguments = {}

    def capture(block, args, kwargs):
        if len(args) > 1 or (not args and "hidden_states" not in kwargs):
            raise ValueError("Expected one positional or keyword hidden-state tensor.")
        arguments[_block_type(block)] = {key: value for key, value in kwargs.items() if key != "hidden_states"}
        if len(arguments) == len(representatives):
            raise _CapturedBlockInputs

    with ExitStack() as hooks:
        for block in representatives.values():
            handle = block.register_forward_pre_hook(capture, with_kwargs=True)
            hooks.callback(handle.remove)
        try:
            model(input_ids=ids, use_cache=False)
        except _CapturedBlockInputs:
            pass
    if set(arguments) != set(representatives):
        raise RuntimeError("The model did not visit every text block type during calibration.")
    return arguments


def _split_budget(capacities, target, floors=None):
    """Round a uniform fraction by cumulative capacity, honoring required zeros."""
    total = sum(capacities)
    if not 0 <= target <= total:
        raise ValueError(f"Cannot select {target} from capacity {total}.")
    quotas = []
    previous = 0
    prefix = 0
    for capacity in capacities:
        prefix += capacity
        running = prefix * target // total if total else 0
        quotas.append(running - previous)
        previous = running
    if floors is None:
        return quotas
    if sum(floors) > target:
        raise ValueError("Required zeros exceed the pruning budget.")
    quotas = [max(value, floor) for value, floor in zip(quotas, floors, strict=True)]
    surplus = sum(quotas) - target
    if surplus:
        available = [value - floor for value, floor in zip(quotas, floors, strict=True)]
        reclaimed = _split_budget(available, surplus)
        quotas = [value - count for value, count in zip(quotas, reclaimed, strict=True)]
    return quotas


def _wanda(weight, input_squares, budget):
    rows, columns = weight.shape
    zeros = (columns - torch.count_nonzero(weight, dim=1)).tolist()
    quotas = _split_budget([columns] * rows, budget, zeros)
    norms = input_squares.sqrt()
    ranks = torch.arange(columns, device=weight.device)
    for start in range(0, rows, 256):
        values = weight[start:start + 256]
        keep_first = torch.tensor(quotas[start:start + values.shape[0]], device=weight.device)
        score = values.float().abs().mul_(norms)
        score.masked_fill_(values == 0, -torch.inf)
        order = score.argsort(dim=1, stable=True)
        mask = torch.empty_like(values, dtype=torch.bool)
        mask.scatter_(1, order, ranks[None] < keep_first[:, None])
        values.masked_fill_(mask, 0)


def _inverse_factor(gram, sample_count):
    # Accumulated finite-precision Gram products can differ between triangles.
    hessian = gram.copy_((gram + gram.T) / sample_count)
    diagonal = hessian.diagonal()
    dead = diagonal == 0
    diagonal.masked_fill_(dead, 1)
    undamped = diagonal.clone()
    mean_diagonal = float(undamped.mean())
    if not isfinite(mean_diagonal) or mean_diagonal <= 0:
        raise RuntimeError("SparseGPT calibration produced an invalid Hessian diagonal.")

    attempts = []
    for damping in (0.01, 0.03, 0.1, 0.3, 1.0):
        diagonal.copy_(undamped + damping * mean_diagonal)
        factor, info = torch.linalg.cholesky_ex(hessian)
        failure = int(info)
        if failure:
            attempts.append((damping, "Hessian", failure))
            del factor
            continue
        inverse = torch.cholesky_inverse(factor)
        del factor
        inverse.copy_((inverse + inverse.T) * 0.5)
        upper, info = torch.linalg.cholesky_ex(inverse, upper=True)
        del inverse
        failure = int(info)
        if not failure and bool(torch.isfinite(upper.diagonal()).all()):
            return upper, dead, damping
        attempts.append((damping, "inverse Hessian", failure))
        del upper
    raise RuntimeError(f"SparseGPT Hessian factorization failed across damping attempts: {attempts}.")


def _sparsegpt(weight, upper, dead, budget, columns_per_group=128, *, parent_keep=None):
    """Use the SparseGPT block mask and error-compensation rule with exact quotas."""
    if budget == 0:
        return
    if budget == weight.numel():
        weight.zero_()
        return
    matrix = weight.float().clone() if weight.dtype == torch.float32 else weight.float()
    rows, columns = matrix.shape
    matrix.masked_fill_(dead, 0)
    starts = list(range(0, columns, columns_per_group))
    ends = starts[1:] + [columns]
    mandatory = dead.expand(rows, columns)
    if parent_keep is not None:
        mandatory = mandatory | ~parent_keep.to(weight.device)
    required = [int(mandatory[:, first:last].sum()) for first, last in zip(starts, ends, strict=True)]
    slots = [rows * (last - first) for first, last in zip(starts, ends, strict=True)]
    quotas = _split_budget(slots, budget, required)
    for first, last, count in zip(starts, ends, quotas, strict=True):
        tile = matrix[:, first:last].clone()
        factor = upper[first:last, first:last]
        delta = torch.empty_like(tile)
        importance = tile.square().div_(factor.diagonal().square())
        importance.masked_fill_(mandatory[:, first:last], -torch.inf)
        dropped = torch.zeros_like(tile, dtype=torch.bool)
        if count:
            indices = importance.flatten().topk(count, largest=False, sorted=False).indices
            dropped.view(-1).scatter_(0, indices, True)
        for offset in range(last - first):
            current = tile[:, offset]
            pruned = current.masked_fill(dropped[:, offset], 0)
            error = (current - pruned) / factor[offset, offset]
            matrix[:, first + offset].copy_(pruned)
            delta[:, offset].copy_(error)
            if offset + 1 < last - first:
                tile[:, offset + 1:].addr_(error, factor[offset, offset + 1:], alpha=-1)
        if last < columns:
            matrix[:, last:].addmm_(delta, upper[first:last, last:], alpha=-1)
    if not bool(torch.isfinite(matrix).all()):
        raise RuntimeError("SparseGPT weight compensation produced non-finite values.")
    weight.copy_(matrix)


def _layer_statistics(block, hidden, arguments, selected, method, batch_size):
    samples = {}
    sums = {}

    def capture(name):
        def hook(_module, inputs, kwargs):
            if name in samples:
                raise RuntimeError(f"More than one calibration call to {name} in a text block.")
            samples[name] = inputs[0] if inputs else kwargs["input"]

        return hook

    with ExitStack() as hooks:
        for name, linear in selected.items():
            handle = linear.register_forward_pre_hook(capture(name), with_kwargs=True)
            hooks.callback(handle.remove)
        for batch in hidden.split(batch_size):
            block(batch, **arguments[batch.shape[0]][_block_type(block)])
            if samples.keys() != selected.keys():
                raise RuntimeError("Not all requested Linear modules received calibration inputs.")
            sources = {}
            for name, value in samples.items():
                sources.setdefault(id(value), []).append(name)
            grouped = {tuple(sorted(names)): samples[names[0]] for names in sources.values()}
            if sums and sums.keys() != grouped.keys():
                raise RuntimeError("A Linear input changed its sharing pattern across calibration batches.")
            for names, value in grouped.items():
                tokens = value.reshape(-1, value.shape[-1]).float()
                if method == "wanda":
                    update = tokens.square().sum(dim=0)
                    if names in sums:
                        sums[names].add_(update)
                    else:
                        sums[names] = update
                else:
                    if names not in sums:
                        sums[names] = torch.zeros((tokens.shape[1], tokens.shape[1]), device=tokens.device, dtype=tokens.dtype)
                    sums[names].addmm_(tokens.T, tokens)
            samples.clear()
    return sums


@torch.inference_mode()
def prune_baseline(model, ids, modules, sparsity, method, *, project=None, log=None, batch_size=4, parent=None):
    """Mutate selected in-memory Linear weights and report selected and realized zeros.

    `ids` contains unpadded, equal-length calibration windows. `project` is
    accepted for the comparison runner's uniform interface. `log` receives one
    dictionary per completed block. The checkpoint and cache files are read-only.
    """
    method = method.lower()
    if method not in {"wanda", "sparsegpt"}:
        raise ValueError(f"Unsupported baseline {method!r}.")
    if ids.ndim != 2 or ids.numel() == 0 or batch_size < 1 or not modules:
        raise ValueError("Provide token windows, a positive batch size, and Linear modules.")
    rate = Decimal(str(sparsity))
    if not rate.is_finite() or not 0 <= rate <= 1:
        raise ValueError("Sparsity must be a fraction in [0, 1].")

    started = perf_counter()
    model.eval()
    path, blocks = _text_blocks(model, None)
    block_keys = list(blocks.named_children())
    selected = [{f"{path}.{key}.{name}": module for name, module in block.named_modules()
                 if f"{path}.{key}.{name}" in modules} for key, block in block_keys]
    discovered = {name: module for group in selected for name, module in group.items()}
    if discovered != modules or any(not isinstance(module, nn.Linear) for module in modules.values()):
        raise ValueError("Each target must be a distinct Linear inside the supplied model's text blocks.")
    if len({id(module.weight) for module in modules.values()}) != len(modules):
        raise ValueError("The selected Linear modules contain shared weights.")
    names = list(discovered)
    sizes = [discovered[name].weight.numel() for name in names]
    total_weights = sum(sizes)
    numerator, denominator = rate.as_integer_ratio()
    target_pruned = total_weights * numerator // denominator
    floors = None
    if method == "wanda":
        floors = [size - int(torch.count_nonzero(discovered[name].weight)) for name, size in zip(names, sizes, strict=True)]
    elif parent is not None:
        floors = [parent.modules[name]["pruned"] for name in names]
    targets = dict(zip(names, _split_budget(sizes, target_pruned, floors), strict=True))

    embedding = model.get_input_embeddings()
    device = embedding.weight.device
    if any(module.weight.device != device for module in modules.values()):
        raise ValueError("The baselines expect the model on one device.")
    ids = ids.to(device=device, dtype=torch.long)
    batch_size = min(batch_size, ids.shape[0])
    arguments = {size: _replay_arguments(model, blocks, ids[:size]) for size in {batch_size, ids.shape[0] % batch_size} if size}
    hidden = embedding(ids)
    actual_pruned = 0
    last = max(index for index, group in enumerate(selected) if group)
    previous_precision = torch.get_float32_matmul_precision()
    if method == "sparsegpt":
        torch.set_float32_matmul_precision("highest")
    try:
        for index, (_, block) in enumerate(block_keys[:last + 1]):
            block_started = perf_counter()
            group = selected[index]
            damping_by_group = []
            if group:
                stats = _layer_statistics(block, hidden, arguments, group, method, batch_size)
                for shared, accumulator in stats.items():
                    if method == "wanda":
                        for name in shared:
                            _wanda(group[name].weight, accumulator, targets[name])
                    else:
                        upper, dead, damping = _inverse_factor(accumulator, ids.shape[0])
                        damping_by_group.append({"modules": list(shared), "damping_fraction": damping})
                        for name in shared:
                            keep = parent.keep(name) if parent is not None else None
                            _sparsegpt(group[name].weight, upper, dead, targets[name], parent_keep=keep)
                        del upper, dead
                del stats
            block_pruned = sum(module.weight.numel() - int(torch.count_nonzero(module.weight)) for module in group.values())
            if parent is not None:
                for name, module in group.items():
                    old_keep = parent.keep(name).to(module.weight.device)
                    if bool((module.weight.ne(0) & ~old_keep).any()):
                        raise ValueError(f"{name}: the baseline restored an existing zero.")
            actual_pruned += block_pruned
            if index < last:
                for batch in hidden.split(batch_size):
                    output = block(batch, **arguments[batch.shape[0]][_block_type(block)])
                    batch.copy_(output if isinstance(output, torch.Tensor) else output[0])
            if log is not None:
                log({"event": "baseline_block", "method": method, "block": index,
                     "target_pruned": sum(targets[name] for name in group), "actual_pruned": block_pruned,
                     "hessian_damping": damping_by_group,
                     "elapsed_seconds": perf_counter() - block_started})
    finally:
        if method == "sparsegpt":
            torch.set_float32_matmul_precision(previous_precision)
    return {
        "method": method, "total_weights": total_weights, "target_pruned": target_pruned,
        "actual_pruned": actual_pruned, "sparsity": actual_pruned / total_weights,
        "calibration_windows": ids.shape[0], "window_length": ids.shape[1],
        "protocol": "sequential_text_blocks_with_exact_uniform_selection_quotas",
        "selection_group": "output_row" if method == "wanda" else "128_input_columns",
        "weight_compensation": method == "sparsegpt", "elapsed_seconds": perf_counter() - started,
    }
