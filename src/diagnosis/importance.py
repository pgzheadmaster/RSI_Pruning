"""Run one model-authored weight-importance diagnosis for a module."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch

from .examples import WANDA
from .information import capture_information
from .validator import run_program


_IMPORTANCE_TEMPLATE = """def importance(api, module):
    valid = api.token_mask()
    W = api.weight(module).float()
    X = api.input(module)[valid].float()
    Y = api.output(module)[valid].float()
    input_l2 = X.norm(dim=0, keepdim=True)
    output_l2 = Y.norm(dim=0).unsqueeze(1)
    module_info = api.structure(module)
    scores = {expression}
    if scores.shape == (1, W.shape[0], W.shape[1]):
        scores = scores.squeeze(0)
    return scores
"""


_TASK = """Fill the missing score expression in the fixed Python function below.
The framework supplies the rest of the function. Submit one line of Python in
the form scores = <your expression>. Choose the formula yourself.

W is [out_channels, in_channels]. X and Y contain the same valid tokens and
have shapes [valid_tokens, in_channels] and [valid_tokens, out_channels].
input_l2 [1, in_channels] and output_l2 [out_channels, 1] can broadcast with W
directly. module_info is a metadata dictionary and torch is available.
Return a finite real score for each W[i, j]. Higher scores favor retention.

Fixed function:
"""


def _unfence(source: str) -> str:
    source = source.strip()
    fence = chr(96) * 3
    if source.startswith(fence) and source.endswith(fence):
        _, separator, body = source.partition('\n')
        if not separator:
            raise ValueError('Place content on a new line inside the fence.')
        return body[:-3].strip()
    return source


def _score_expression(reply: str) -> str:
    """Extract the single expression submitted by the model."""
    statement_list = ast.parse(_unfence(reply), mode="exec").body
    if len(statement_list) == 1:
        statement = statement_list[0]
        if isinstance(statement, ast.Expr):
            return ast.unparse(statement.value)
        if (
            isinstance(statement, ast.Assign) and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name) and statement.targets[0].id == "scores"
        ):
            return ast.unparse(statement.value)
    raise ValueError("Submit only one expression as scores = <expression>.")


@torch.no_grad()
def _generate(
    model, tokenizer, messages: list[dict[str, str]], *, max_new_tokens: int = 950, assistant_prefix: str = "",
) -> str:
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(rendered + assistant_prefix, add_special_tokens=False, return_tensors="pt")
    inputs = inputs.to(model.get_input_embeddings().weight.device)
    generated = model.generate(
        input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
        max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
    )
    return assistant_prefix + tokenizer.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def _publish(output: Path, code: str, job: Path, report: dict[str, Any]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".importance-", dir=output.parent) as work:
        bundle = Path(work) / "result"
        bundle.mkdir()
        (bundle / "importance.py").write_text(code, encoding="utf-8")
        (bundle / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        shutil.copyfile(job / "scores.pt", bundle / "scores.pt")
        bundle.rename(output)


def run_session(
    generate, snapshot: dict[str, Any], output: Path, *,
    allow_wanda: bool = False, provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate and validate a fresh score expression for this observation."""
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Choose a new output directory.")
    weight = snapshot["weight"]
    capture = snapshot["captures"][0]
    mask = snapshot["token_mask"]
    valid_tokens = int(mask.sum())
    if (
        weight.ndim != 2 or mask.dtype != torch.bool or valid_tokens == 0
        or capture["input"].shape != (*mask.shape, weight.shape[1])
        or capture["output"].shape != (*mask.shape, weight.shape[0])
    ):
        raise ValueError("Provide aligned Linear observations with at least one valid token.")
    context = {
        **snapshot["metadata"],
        "weight_shape": list(weight.shape),
        "input_shape": [valid_tokens, weight.shape[1]],
        "output_shape": [valid_tokens, weight.shape[0]],
        "valid_tokens": valid_tokens,
    }
    task = _TASK + _IMPORTANCE_TEMPLATE.format(expression="<EXPRESSION>")
    if allow_wanda:
        task += "\n" + WANDA
    messages = [
        {"role": "system", "content": task},
        {"role": "user", "content": f"Submit a single score expression with exact output shape {list(weight.shape)}.\n" + json.dumps(context)},
    ]
    expression = _score_expression(generate(messages))
    code = _IMPORTANCE_TEMPLATE.format(expression=expression)
    print(f"D1 score expression: {expression}", flush=True)
    with tempfile.TemporaryDirectory(prefix="rsi-importance-session-") as temporary:
        directory = Path(temporary)
        snapshot_path = directory / "observation.pt"
        job = directory / "worker"
        torch.save(snapshot, snapshot_path)
        result = run_program(code, "importance", snapshot_path, job)
        report = {
            "module": context,
            "expression": expression,
            "validation": result,
            "wanda_example_in_prompt": allow_wanda,
            "provenance": provenance or {},
        }
        _publish(output, code, job, report)
    return report


def main() -> None:
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--module", required=True)
    parser.add_argument("--calibration", type=Path, required=True, help="UTF-8 text, one sample per line")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--wanda-example", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory.")

    raw = args.calibration.read_bytes()
    texts = [line for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not texts:
        parser.error("Provide nonempty calibration text.")
    checkpoint = args.checkpoint.resolve(strict=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    tokenizer.padding_side = "left"
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    batch = {
        "input_ids": tokens["input_ids"],
        "attention_mask": tokens["attention_mask"],
        "use_cache": False,
    }
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": args.device},
    )
    model.eval()
    snapshot = capture_information(model, batch, args.module)
    report = run_session(
        lambda messages: _generate(
            model, tokenizer, messages, max_new_tokens=160, assistant_prefix="scores = ",
        ),
        snapshot, args.output_dir, allow_wanda=args.wanda_example,
        provenance={
            "checkpoint": str(checkpoint),
            "calibration_file": str(args.calibration.resolve()),
            "calibration_sha256": hashlib.sha256(raw).hexdigest(),
            "samples": len(texts),
            "max_length": 128,
        },
    )
    print(f"VALIDATED {report['validation']} at {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
