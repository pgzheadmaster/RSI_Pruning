"""Minimal evolutionary policy archive (Parent + Inspiration + short Lessons) for Stage-2 RSI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_history(path: Path | None) -> dict[str, Any]:
    if path is None or not Path(path).is_file():
        return {"entries": [], "lessons": []}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data.setdefault("entries", [])
    data.setdefault("lessons", [])
    return data


def save_history(path: Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def select_context(history: dict[str, Any], *, max_lessons: int = 5) -> dict[str, Any]:
    """Select 1 Parent (latest promoted best), 1 distinct Inspiration, and up to max_lessons short lessons."""
    entries = history.get("entries") or []
    if not entries:
        return {"parent": None, "inspiration": None, "lessons": (history.get("lessons") or [])[-max_lessons:]}

    # Parent: prefer most recent entry marked role == "best", else best score_vs_wanda
    bests = [e for e in entries if e.get("role") == "best"]
    parent = bests[-1] if bests else min(entries, key=lambda e: float((e.get("metrics") or {}).get("score_vs_wanda", 9.9)))

    # Inspiration: most recent entry with a different id and different role/code (e.g. distinct scoring or runner-up)
    alts = [e for e in reversed(entries) if e.get("id") != parent.get("id") and e.get("code", "").strip() != parent.get("code", "").strip()]
    inspiration = alts[0] if alts else None

    lessons = [str(x).strip() for x in (history.get("lessons") or []) if str(x).strip()][-max_lessons:]
    return {"parent": parent, "inspiration": inspiration, "lessons": lessons}


def append_generation(
    history: dict[str, Any],
    *,
    gen: int,
    editor: str,
    editor_sparsity: float,
    winner: dict[str, Any],
    alt: dict[str, Any] | None = None,
    lesson: str = "",
    max_lessons: int = 6,
) -> dict[str, Any]:
    updated = {
        "entries": list(history.get("entries") or []),
        "lessons": list(history.get("lessons") or []),
    }
    updated["entries"].append({
        "id": winner["id"],
        "role": "best",
        "gen": gen,
        "editor": editor,
        "editor_sparsity": editor_sparsity,
        "based_on": winner.get("based_on", "wanda"),
        "summary": winner.get("summary", ""),
        "code": winner["code"],
        "metrics": winner.get("metrics", {}),
    })
    if alt is not None and alt.get("code", "").strip() != winner["code"].strip():
        updated["entries"].append({
            "id": alt["id"],
            "role": "inspiration",
            "gen": gen,
            "editor": editor,
            "editor_sparsity": editor_sparsity,
            "based_on": alt.get("based_on", "wanda"),
            "summary": alt.get("summary", ""),
            "code": alt["code"],
            "metrics": alt.get("metrics", {}),
        })
    clean_lesson = str(lesson).strip()
    if clean_lesson:
        updated["lessons"].append(f"[Gen {gen}] {clean_lesson[:240]}")
        updated["lessons"] = updated["lessons"][-max_lessons:]
    return updated
