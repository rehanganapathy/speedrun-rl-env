from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any, Iterable


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(rows: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def prompt_completion_to_text(prompt: str, completion: str) -> str:
    return prompt.rstrip() + "\n" + completion.lstrip()


def rows_to_autotrain_text(rows: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    formatted: list[dict[str, str]] = []
    for row in rows:
        if "text" in row:
            text = str(row["text"]).strip()
        else:
            text = prompt_completion_to_text(str(row["prompt"]), str(row["completion"]))
        formatted.append({"text": text})
    return formatted


def split_rows(
    rows: list[dict[str, Any]],
    train_ratio: float = 0.9,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not rows:
        return [], []

    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)

    if len(shuffled) == 1:
        return shuffled, []

    train_count = int(round(len(shuffled) * train_ratio))
    train_count = max(1, min(train_count, len(shuffled) - 1))
    return shuffled[:train_count], shuffled[train_count:]
