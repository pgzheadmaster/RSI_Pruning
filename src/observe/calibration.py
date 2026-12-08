"""Run full text-backbone Observe on one C4 training shard."""

from __future__ import annotations

import argparse
import gzip
import inspect
import json
import random
import shutil
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from pruning.benchmark_data import sha256
from pruning.evaluation import _load_model
from pruning.packed import PackedParent

from .structure import inspect_structure
from .weights import read_weight


def _write_record(stream, **record):
    record = {"time": datetime.now().astimezone().isoformat(), **record}
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def sample_c4(archive, tokenizer, *, samples, sequence_length, seed):
    """Draw distinct documents in a seeded order and take one raw token window each."""
    if samples < 1 or sequence_length < 1:
        raise ValueError("Sample count and sequence length must be positive.")

    with gzip.open(archive, "rb") as stream:
        document_count = sum(1 for _ in stream)
    if samples > document_count:
        raise ValueError(f"Requested {samples} documents from {document_count} rows.")

    rng = random.Random(seed)
    document_order = rng.sample(range(document_count), document_count)
    pool_size = max(512, samples * 16)
    token_rows, windows = [], []
    for first in range(0, document_count, pool_size):
        pool = document_order[first:first + pool_size]
        wanted = set(pool)
        texts = {}
        with gzip.open(archive, "rb") as stream:
            for row, line in enumerate(stream):
                if row in wanted:
                    texts[row] = json.loads(line)["text"]
                    if len(texts) == len(wanted):
                        break

        for offset in range(0, len(pool), 64):
            document_rows = pool[offset:offset + 64]
            encoded = tokenizer(
                [texts[row] for row in document_rows],
                add_special_tokens=False,
                return_attention_mask=False,
                return_token_type_ids=False,
                verbose=False,
            )["input_ids"]
            for document_row, ids in zip(document_rows, encoded):
                if len(ids) < sequence_length:
                    continue
                start = rng.randrange(len(ids) - sequence_length + 1)
                stop = start + sequence_length
                windows.append({
                    "window": len(windows), "document_row": document_row,
                    "start_token": start, "stop_token": stop,
                    "document_tokens": len(ids),
                })
                token_rows.append(ids[start:stop])
                if len(token_rows) == samples:
                    return torch.tensor(token_rows, dtype=torch.long), windows, document_count

    raise ValueError(f"Only {len(token_rows)} documents contain {sequence_length} tokens.")


def _text_linears(model, structure, structure_log):
    config = model.config.get_text_config()
    layer_types = getattr(config, "layer_types", None) or [None] * structure["block_count"]
    if len(layer_types) != structure["block_count"]:
        raise ValueError("Checkpoint layer types do not match the loaded text backbone.")
    _write_record(structure_log, event="backbone", **{
        key: value for key, value in structure.items() if key != "blocks"
    })

    modules = {}
    module_blocks = {}
    for block_index, (block, layer_type) in enumerate(zip(structure["blocks"], layer_types)):
        linear_names = []
        for entry in block["modules"]:
            name = entry["name"]
            module = model.get_submodule(name)
            if isinstance(module, nn.Linear):
                modules[name] = module
                module_blocks[name] = block_index
                linear_names.append(name)
        if not linear_names:
            raise ValueError(f"No Linear found within {block['name']}.")
        _write_record(
            structure_log, event="block", block_index=block_index, layer_type=layer_type,
            linear_count=len(linear_names), linear_names=linear_names, **block,
        )
    return modules, module_blocks


def _log_weights(model, modules, module_blocks, stream):
    for name, module in modules.items():
        weight = module.weight.detach()
        zero_count = weight.numel() - int(weight.count_nonzero())
        sample = read_weight(model, name, selection=(slice(0, 2), slice(0, 8)))
        _write_record(
            stream, block_index=module_blocks[name], module=name, shape=list(weight.shape),
            dtype=str(weight.dtype), weight_count=weight.numel(), zero_count=zero_count,
            sparsity=zero_count / weight.numel(), sample_2x8=sample.float().tolist(),
        )


@torch.inference_mode()
def capture_statistics(model, input_ids, modules, *, batch_size, progress):
    """Stream each Linear's input and output L2 accumulators on the model device."""
    if batch_size < 1 or input_ids.ndim != 2 or input_ids.numel() == 0:
        raise ValueError("Expected nonempty two-dimensional input IDs and a positive batch size.")
    device = model.get_input_embeddings().weight.device
    stats = {
        name: {
            "calls": 0, "batches": 0, "valid_tokens": 0, "last_batch": -1,
            "input_sum_sq": torch.zeros(module.in_features, device=module.weight.device),
            "output_sum_sq": torch.zeros(module.out_features, device=module.weight.device),
        }
        for name, module in modules.items()
    }
    extra = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}
    batch_index = 0

    def hook_for(name):
        state = stats[name]

        def capture(_module, args, kwargs, output):
            source = args[0] if args else kwargs["input"]
            source_rows = source.reshape(-1, source.shape[-1])
            output_rows = output.reshape(-1, output.shape[-1])
            if source_rows.shape[0] != output_rows.shape[0]:
                raise ValueError(f"Mismatched input and output token counts in {name}.")
            if state["calls"] == 0:
                state.update(
                    first_input_shape=list(source.shape), first_output_shape=list(output.shape),
                    input_dtype=str(source.dtype), output_dtype=str(output.dtype),
                    input_sample_2x8=source_rows[:2, :8].float().tolist(),
                    output_sample_2x8=output_rows[:2, :8].float().tolist(),
                )
            for key, rows in (("input", source_rows), ("output", output_rows)):
                l2 = torch.linalg.vector_norm(rows, dim=0, dtype=torch.float32)
                state[f"{key}_sum_sq"].add_(l2.square_())
            state["calls"] += 1
            state["valid_tokens"] += source_rows.shape[0]
            if state["last_batch"] != batch_index:
                state["batches"] += 1
                state["last_batch"] = batch_index

        return capture

    elapsed_from = perf_counter()
    samples_seen = 0
    with ExitStack() as hooks:
        for name, module in modules.items():
            handle = module.register_forward_hook(hook_for(name), with_kwargs=True)
            hooks.callback(handle.remove)
        for batch_index, ids in enumerate(input_ids.split(batch_size), start=1):
            start = perf_counter()
            model(input_ids=ids.to(device), use_cache=False, **extra)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            samples_seen += ids.shape[0]
            _write_record(
                progress, batch=batch_index, samples_done=samples_seen,
                samples_total=input_ids.shape[0], batch_tokens=ids.numel(),
                valid_tokens=samples_seen * input_ids.shape[1],
                batch_seconds=round(perf_counter() - start, 4),
                elapsed_seconds=round(perf_counter() - elapsed_from, 3),
            )

    incomplete = [
        name for name, state in stats.items()
        if state["valid_tokens"] != input_ids.numel() or state["batches"] != batch_index
    ]
    if incomplete:
        raise RuntimeError(f"Calibration token coverage is incomplete for {incomplete}.")
    return stats, batch_index


def run(checkpoint, archive, output, *, device, samples, sequence_length, seed, batch_size,
        parent_manifest=None, calibration_from=None):
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint.resolve(strict=True)
    archive = archive.resolve(strict=True)
    with (logs / "observe.load.jsonl").open("w", encoding="utf-8") as log:
        model, tokenizer = _load_model(checkpoint, device)
        parent = PackedParent(parent_manifest, verify=True) if parent_manifest else None
        if parent:
            parent.apply(model)
        embedding = model.get_input_embeddings().weight
        _write_record(
            log, checkpoint=str(checkpoint), model=type(model).__name__,
            device=str(embedding.device), dtype=str(embedding.dtype),
            gpu=torch.cuda.get_device_name(embedding.device) if embedding.is_cuda else None,
        )

    token_path = output / "calibration_input_ids.pt"
    calibration_log = logs / "observe.calibration.jsonl"
    if calibration_from:
        source = Path(calibration_from).resolve(strict=True)
        recorded = json.loads((source / "observe_report.json").read_text(encoding="utf-8"))
        if (recorded["checkpoint"], recorded["samples"], recorded["sequence_length"], recorded["seed"]) != (
            str(checkpoint), samples, sequence_length, seed
        ):
            raise ValueError("The shared calibration geometry and checkpoint must match.")
        shutil.copyfile(source / "calibration_input_ids.pt", token_path)
        shutil.copyfile(source / "logs/observe.calibration.jsonl", calibration_log)
        input_ids = torch.load(token_path, map_location="cpu", weights_only=True)
    else:
        input_ids, windows, documents = sample_c4(
            archive, tokenizer, samples=samples, sequence_length=sequence_length, seed=seed
        )
        torch.save(input_ids, token_path)
        with calibration_log.open("w", encoding="utf-8") as log:
            _write_record(
                log, event="calibration", dataset="allenai/c4", subset="en", split="train",
                archive=str(archive), archive_sha256=sha256(archive), document_count=documents,
                tokenizer=type(tokenizer).__name__, seed=seed, samples=samples,
                sequence_length=sequence_length, valid_tokens=input_ids.numel(),
                token_file=str(token_path), token_file_sha256=sha256(token_path),
            )
            for window in windows:
                _write_record(log, event="window", **window)
    print(f"Calibration ready: {samples} x {sequence_length} tokens.", flush=True)

    structure = inspect_structure(model)
    with (logs / "observe.structure.jsonl").open("w", encoding="utf-8") as log:
        modules, module_blocks = _text_linears(model, structure, log)
    with (logs / "observe.weights.jsonl").open("w", encoding="utf-8") as log:
        _log_weights(model, modules, module_blocks, log)

    print(f"Observing {len(modules)} Linear modules across {structure['block_count']} blocks.", flush=True)
    with (logs / "observe.capture.jsonl").open("w", encoding="utf-8", buffering=1) as progress:
        stats, batches = capture_statistics(model, input_ids, modules, batch_size=batch_size, progress=progress)

    channel_l2 = {}
    with (logs / "observe.activations.jsonl").open("w", encoding="utf-8") as log:
        for name, state in stats.items():
            state.pop("last_batch")
            for kind in ("input", "output"):
                values = state.pop(f"{kind}_sum_sq").sqrt().cpu()
                channel_l2.setdefault(name, {})[kind] = values
                state[f"{kind}_channel_l2"] = {
                    "min": float(values.min()), "mean": float(values.mean()), "max": float(values.max())
                }
            _write_record(log, module=name, block_index=module_blocks[name], **state)
    torch.save(channel_l2, output / "activation_channel_l2.pt")

    report = {
        "checkpoint": str(checkpoint), "block_path": structure["block_path"],
        "block_count": structure["block_count"], "observed_linears": len(modules),
        "samples": samples, "sequence_length": sequence_length,
        "valid_tokens_per_linear": input_ids.numel(), "batches": batches,
        "seed": seed, "archive": str(archive), "logs": str(logs),
    }
    if parent:
        if set(parent.modules) != set(modules):
            raise ValueError("The parent mask must cover exactly the observed Linears.")
        report.update(parent_mask_manifest=str(parent.path), parent_mask_sha256=parent.digest,
                      parent_pruned=parent.pruned)
    (output / "observe_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--parent-mask", type=Path)
    parser.add_argument("--calibration-from", type=Path)
    args = parser.parse_args()
    run(
        args.checkpoint, args.archive, args.output.resolve(), device=args.device,
        samples=args.samples, sequence_length=args.sequence_length, seed=args.seed,
        batch_size=args.batch_size,
        parent_manifest=args.parent_mask, calibration_from=args.calibration_from,
    )


if __name__ == "__main__":
    main()
