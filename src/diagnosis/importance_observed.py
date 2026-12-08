"""Run D1 from a completed streaming Observe run."""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from pruning.benchmark_data import sha256
from pruning.evaluation import _load_model

from .examples import WANDA
from .importance import _generate, _score_expression
from .information import Information
from .validator import _BUILTINS, _compile_program, _limit_worker_memory, _tensor_function


_TEMPLATE = """def importance(api, module):
    W = api.weight(module).float()
    module_info = api.structure(module)
    input_l2 = module_info["input_l2"].unsqueeze(0)
    output_l2 = module_info["output_l2"].unsqueeze(1)
    scores = {expression}
    return scores
"""

_TASK = """You are the Ornith model defining how to score your own weights for unstructured pruning.
Fill only the score expression in the fixed function. The same expression will run on your
attention and MLP linears. Return a single one-line scores assignment; do not add prose.
W is a float32 weight matrix [out_channels, in_channels].
input_l2 has shape [1, in_channels] and output_l2 has shape [out_channels, 1].
They are channel L2 norms of your actual X and Y over all calibration tokens.
module_info provides name, block_index, layer_type, weight_shape, valid_tokens, and the raw channel norms.
Use W, input_l2, output_l2, module_info and ordinary torch tensor operations.
Return one finite real score per W[i, j]. Larger scores favor retention.
Choose the formula yourself; the example is optional.
"""


def _records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _append(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def _observations(root):
    report = json.loads((root / "observe_report.json").read_text(encoding="utf-8"))
    logs = root / "logs"
    layers = {row["block_index"]: row["layer_type"] for row in _records(logs / "observe.structure.jsonl")[1:]}
    activation = {row["module"]: row for row in _records(logs / "observe.activations.jsonl")}
    weights = _records(logs / "observe.weights.jsonl")
    if len(weights) != report["observed_linears"] or {row["module"] for row in weights} != activation.keys():
        raise ValueError("Weights and activations must cover the same observed linears.")
    rows = {}
    for weight in weights:
        name = weight["module"]
        act = activation[name]
        if act["valid_tokens"] != report["valid_tokens_per_linear"]:
            raise ValueError(f"Incomplete calibration coverage for {name}.")
        rows[name] = {
            "name": name, "block_index": weight["block_index"], "layer_type": layers[weight["block_index"]],
            "weight_shape": weight["shape"], "weight_sample": weight["sample_2x8"],
            "valid_tokens": act["valid_tokens"],
            "input_l2_summary": act["input_channel_l2"], "output_l2_summary": act["output_channel_l2"],
        }
    return report, rows


def _prompt(report, rows):
    examples = {}
    for name, row in rows.items():
        key = (row["layer_type"], name.rsplit(".", 1)[-1])
        examples.setdefault(key, row)
    return [
        {"role": "system", "content": _TASK + "\n" + _TEMPLATE.format(expression="<EXPRESSION>") + "\n" + WANDA},
        {"role": "user", "content": json.dumps({
            "calibration": "C4 English train",
            "samples": report["samples"], "sequence_length": report["sequence_length"],
            "valid_tokens_per_linear": report["valid_tokens_per_linear"],
            "blocks": report["block_count"], "linears": len(rows),
            "observed_examples": list(examples.values()),
        })},
    ]


def _make_program(reply):
    expression = _score_expression(reply)
    names = {"W", "input_l2", "output_l2", "module_info", "torch"} | _BUILTINS
    for node in ast.walk(ast.parse(expression, mode="eval")):
        if isinstance(node, ast.Name) and node.id not in names:
            raise ValueError(f"Unknown name in score expression: {node.id}.")
    code = _TEMPLATE.format(expression=expression)
    _compile_program(code, "importance")
    return expression, code


def iter_scores(observed, code, *, module=None, limit_memory=False):
    """Yield exact per-module score tensors from original weights and cached activation norms."""
    report, rows = _observations(observed)
    if module is not None:
        rows = {module: rows[module]}
    checkpoint = Path(report["checkpoint"]).resolve(strict=True)
    weight_map = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    norms = torch.load(observed / "activation_channel_l2.pt", map_location="cpu", weights_only=True)
    files = {weight_map[name + ".weight"] for name in rows}
    checked = _compile_program(code, "importance")
    with ExitStack() as stack, torch.inference_mode():
        readers = {
            file: stack.enter_context(safe_open(checkpoint / file, framework="pt", device="cpu"))
            for file in sorted(files)
        }
        if limit_memory:
            _limit_worker_memory()
        score_fn = _tensor_function(checked, "importance")
        for name, metadata in rows.items():
            key = name + ".weight"
            weight = readers[weight_map[key]].get_tensor(key)
            if list(weight.shape) != metadata["weight_shape"] or not torch.equal(
                weight[:2, :8].float(), torch.tensor(metadata["weight_sample"])
            ):
                raise ValueError(f"Checkpoint weight differs from the Observe record for {name}.")
            input_l2, output_l2 = norms[name]["input"], norms[name]["output"]
            if input_l2.shape != (weight.shape[1],) or output_l2.shape != (weight.shape[0],):
                raise ValueError(f"Activation channels do not align with {name}.")
            api = Information({
                "module": name, "weight": weight,
                "metadata": {**metadata, "input_l2": input_l2, "output_l2": output_l2},
            })
            scores = score_fn(api, name)
            if not isinstance(scores, torch.Tensor) or scores.shape != weight.shape:
                shape = list(scores.shape) if isinstance(scores, torch.Tensor) else type(scores).__name__
                raise ValueError(f"{name}: expected {list(weight.shape)} scores, got {shape}.")
            if scores.is_complex() or not torch.isfinite(scores).all().item():
                raise ValueError(f"{name}: scores must be finite real numbers.")
            yield metadata, scores
            del scores


def _worker(observed, output):
    torch.set_num_threads(2)
    code = (output / "importance.py").read_text(encoding="utf-8")
    partial = output / "logs" / "d1.scores.partial.jsonl"
    with partial.open("w", encoding="utf-8") as stream:
        for metadata, scores in iter_scores(observed, code, limit_memory=True):
            numeric = scores.float()
            lowest, highest = numeric.aminmax()
            deviation, mean = torch.std_mean(numeric, correction=0)
            _append(stream, {
                "module": metadata["name"], "block_index": metadata["block_index"],
                "shape": list(scores.shape), "dtype": str(scores.dtype), "valid_tokens": metadata["valid_tokens"],
                "count": scores.numel(), "finite": True,
                "min": float(lowest), "max": float(highest), "mean": float(mean), "std": float(deviation),
                "sample_2x8": scores[:2, :8].tolist(),
            })
    partial.replace(output / "logs" / "d1.scores.jsonl")


def run(observed, output, device):
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    report, rows = _observations(observed)
    messages = _prompt(report, rows)
    (output / "prompt.json").write_text(json.dumps(messages, indent=2) + "\n", encoding="utf-8")
    checkpoint = Path(report["checkpoint"])
    model, tokenizer = _load_model(checkpoint, device)
    prefix = "scores = "
    with (logs / "d1.replies.jsonl").open("w", encoding="utf-8") as replies:
        for attempt in range(1, 4):
            reply = _generate(model, tokenizer, messages, max_new_tokens=128, assistant_prefix=prefix)
            raw = reply[len(prefix):]
            _append(replies, {"attempt": attempt, "prefix": prefix, "raw_output": raw})
            (output / "raw_model_output.txt").write_text(raw, encoding="utf-8")
            try:
                expression, code = _make_program(reply)
                print(f"D1 attempt {attempt}: {expression}", flush=True)
                (output / "importance.py").write_text(code, encoding="utf-8")
                with (logs / f"d1.worker-{attempt}.log").open("w+", encoding="utf-8") as worker_log:
                    result = subprocess.run(
                        [sys.executable, "-m", "diagnosis.importance_observed", "--observe-run", str(observed),
                         "--output-dir", str(output), "--worker"],
                        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2",
                             "MKL_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1"},
                        stdout=worker_log, stderr=subprocess.STDOUT, timeout=600,
                    )
                    if result.returncode:
                        worker_log.seek(0)
                        detail = worker_log.read().strip().splitlines()
                        raise ValueError(detail[-1] if detail else f"Worker exited with {result.returncode}.")
            except (ValueError, SyntaxError) as error:
                _append(replies, {"attempt": attempt, "status": "invalid", "error": str(error)})
                if attempt == 3:
                    raise
                messages.extend([
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": f"Validation failed: {error} Fill only one valid score expression."},
                ])
                continue
            _append(replies, {"attempt": attempt, "status": "valid", "expression": expression})
            break

    summaries = _records(logs / "d1.scores.jsonl")
    if {row["module"] for row in summaries} != rows.keys() or len(summaries) != len(rows):
        raise RuntimeError("Missing complete score coverage.")
    result = {
        "checkpoint": str(checkpoint), "observe_run": str(observed), "expression": expression,
        "block_count": report["block_count"], "linears": len(summaries),
        "weights_scored": sum(row["count"] for row in summaries),
        "valid_tokens_per_linear": report["valid_tokens_per_linear"], "attempts": attempt,
        "program_sha256": sha256(output / "importance.py"),
        "channel_l2_sha256": sha256(observed / "activation_channel_l2.pt"),
        "score_summaries": str(logs / "d1.scores.jsonl"),
    }
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observe-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    observed, output = args.observe_run.resolve(strict=True), args.output_dir.resolve()
    if args.worker:
        _worker(observed, output)
    else:
        run(observed, output, args.device)


if __name__ == "__main__":
    main()
