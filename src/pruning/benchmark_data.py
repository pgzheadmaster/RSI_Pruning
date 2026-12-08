"""Download benchmark data from Chinese mirrors and prepare one fixed Gate."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import shutil
import tempfile
import time
import urllib.request
from http.client import HTTPException
from pathlib import Path
from zipfile import ZipFile


DEFAULT_DATA_DIR = Path("/home/ljx/data/benchmark")
SOURCES = {
    "wikitext2": (
        "wikitext-2-raw-v1.zip",
        "https://modelscope-open.oss-cn-hangzhou.aliyuncs.com/wikitext/wikitext-2-raw-v1.zip",
    ),
    "mmlu": ("mmlu.zip", "https://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/mmlu.zip"),
    "piqa": ("piqa.zip", "https://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/piqa.zip"),
    "arc_challenge": ("ARC.zip", "https://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/ARC.zip"),
    "hellaswag": (
        "hellaswag-validation.jsonl",
        "https://www.modelscope.cn/datasets/opencompass/hellaswag/resolve/master/validation.jsonl",
    ),
}
GATE_FILES = {
    "wikitext2": "wikitext2.txt",
    "mmlu": "mmlu.jsonl",
    "piqa": "piqa.jsonl",
    "arc_challenge": "arc_challenge.jsonl",
    "hellaswag": "hellaswag.jsonl",
}
CHOICE_TASKS = tuple(name for name in GATE_FILES if name != "wikitext2")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(path: Path, url: str) -> None:
    if path.is_file() and path.stat().st_size:
        return
    for attempt in range(4):
        partial = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as stream:
                partial = Path(stream.name)
                with urllib.request.urlopen(url, timeout=35) as response:
                    shutil.copyfileobj(response, stream)
                    expected = response.headers.get("Content-Length")
            size = partial.stat().st_size
            if not size or (expected is not None and size != int(expected)):
                raise OSError(f"Incomplete download for {path.name}.")
            partial.replace(path)
            return
        except (OSError, HTTPException) as error:
            if attempt == 3:
                raise RuntimeError(f"Could not download {path.name} from {url}.") from error
            time.sleep(2 * (attempt + 1))
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)


def _zip_text(archive: ZipFile, basename: str) -> str:
    files = [name for name in archive.namelist() if Path(name).name == basename]
    if len(files) != 1:
        raise ValueError(f"Expected exactly one {basename} in {archive.filename}.")
    return archive.read(files[0]).decode("utf-8-sig")


def _choice(item_id: str, question: str, options: list[str], answer: int) -> dict:
    if not question.strip() or not 2 <= len(options) <= 26 or not 0 <= answer < len(options):
        raise ValueError(f"Invalid labeled validation item {item_id}.")
    if any(not isinstance(option, str) or not option.strip() for option in options):
        raise ValueError(f"Empty option in validation item {item_id}.")
    return {
        "id": item_id, "question": question.strip(),
        "choices": [option.strip() for option in options], "answer": answer,
    }


def _mmlu(path: Path) -> list[dict]:
    items = []
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith("_val.csv"):
                continue
            subject = Path(name).name.removesuffix("_val.csv")
            reader = csv.reader(io.StringIO(archive.read(name).decode("utf-8-sig"), newline=""))
            for index, (question, a, b, c, d, answer) in enumerate(reader):
                items.append(_choice(f"{subject}:{index}", question, [a, b, c, d], "ABCD".index(answer.strip())))
    return items


def _piqa(path: Path) -> list[dict]:
    with ZipFile(path) as archive:
        questions = _zip_text(archive, "dev.jsonl").splitlines()
        labels = _zip_text(archive, "dev-labels.lst").splitlines()
    return [
        _choice(str(index), row["goal"], [row["sol1"], row["sol2"]], int(label))
        for index, (line, label) in enumerate(zip(questions, labels, strict=True))
        for row in [json.loads(line)]
    ]


def _arc(path: Path) -> list[dict]:
    with ZipFile(path) as archive:
        raw = _zip_text(archive, "ARC-Challenge-Dev.jsonl")
    rows = []
    for line in raw.splitlines():
        item = json.loads(line)
        options = item["question"]["choices"]
        labels = [option["label"] for option in options]
        rows.append(_choice(
            str(item["id"]), item["question"]["stem"],
            [option["text"] for option in options], labels.index(item["answerKey"]),
        ))
    return rows


def _hellaswag(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [
            _choice(str(index), item["query"], item["choices"], int(item["gold"]))
            for index, line in enumerate(stream) if line.strip()
            for item in [json.loads(line)]
        ]


def verify_gate(gate: Path) -> dict:
    manifest = json.loads((gate / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("version") != 1 or manifest.get("split") != "validation":
        raise ValueError("Expected a prepared validation Gate manifest.")
    for name, filename in GATE_FILES.items():
        record = manifest["tasks"][name]
        if record["file"] != filename or record["sha256"] != sha256(gate / filename):
            raise ValueError(f"Gate file for {name} changed after preparation.")
    return manifest


def prepare(data_dir: Path, *, questions: int = 256, seed: int = 42) -> dict:
    """Build a Gate from validation splits and record the sample IDs and checksums."""
    if questions < 1:
        raise ValueError("The number of questions must be positive.")
    data_dir = data_dir.resolve()
    gate = data_dir / "gate"
    if gate.exists():
        manifest = verify_gate(gate)
        if manifest["seed"] != seed or manifest["questions_per_task"] != questions:
            raise ValueError("Use a separate data directory for a different Gate sample.")
        return manifest

    cache = data_dir / "raw"
    cache.mkdir(parents=True, exist_ok=True)
    for name, (filename, url) in SOURCES.items():
        _download(cache / filename, url)
        print(f"{name}: {filename} ready", flush=True)

    loaders = {"mmlu": _mmlu, "piqa": _piqa, "arc_challenge": _arc, "hellaswag": _hellaswag}
    with tempfile.TemporaryDirectory(prefix=".gate-", dir=data_dir) as work:
        bundle = Path(work) / "gate"
        bundle.mkdir(mode=0o700)
        with ZipFile(cache / SOURCES["wikitext2"][0]) as archive:
            wiki = _zip_text(archive, "wiki.valid.raw")
        if not wiki.strip():
            raise ValueError("WikiText2 validation text is empty.")
        (bundle / GATE_FILES["wikitext2"]).write_text(wiki, encoding="utf-8", newline="\n")
        tasks = {"wikitext2": {"validation_bytes": len(wiki.encode("utf-8"))}}
        for name in CHOICE_TASKS:
            population = loaders[name](cache / SOURCES[name][0])
            if len(population) < questions:
                raise ValueError(f"{name} validation has {len(population)} rows for {questions} requested questions.")
            if len({item["id"] for item in population}) != len(population):
                raise ValueError(f"{name} validation contains repeated sample IDs.")
            indices = sorted(random.Random(f"{seed}:{name}").sample(range(len(population)), questions))
            with (bundle / GATE_FILES[name]).open("w", encoding="utf-8", newline="\n") as stream:
                for index in indices:
                    stream.write(json.dumps(population[index], ensure_ascii=False) + "\n")
            tasks[name] = {"validation_rows": len(population), "questions": questions}
        for name, task in tasks.items():
            source_name, url = SOURCES[name]
            filename = GATE_FILES[name]
            task.update({
                "file": filename, "sha256": sha256(bundle / filename), "source": url,
                "raw_file": source_name, "raw_sha256": sha256(cache / source_name),
            })
        manifest = {
            "version": 1, "split": "validation", "seed": seed, "questions_per_task": questions, "tasks": tasks,
        }
        (bundle / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n",
        )
        bundle.rename(gate)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--questions", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = prepare(args.data_dir, questions=args.questions, seed=args.seed)
    summary = {name: item.get("questions", item.get("validation_bytes")) for name, item in manifest["tasks"].items()}
    print(json.dumps({"gate": str(args.data_dir.resolve() / "gate"), "sizes": summary}))


if __name__ == "__main__":
    main()

