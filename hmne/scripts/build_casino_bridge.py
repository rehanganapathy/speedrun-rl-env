from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hmne.hf_sft import build_casino_bridge_row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a small CaSiNo bridge dataset for hidden-motive inference.")
    parser.add_argument("--dataset-name", type=str, default="kchawla123/casino")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-examples", type=int, default=400)
    parser.add_argument("--min-prefix-turns", type=int, default=4)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("hmne/data/casino_bridge.jsonl"),
        help="Output prompt/completion JSONL path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: install `datasets` to build CaSiNo bridge data."
        ) from exc

    rng = random.Random(args.seed)
    dataset = load_dataset(args.dataset_name, split=args.split)
    rows = []

    for sample in dataset:
        row = build_casino_bridge_row(sample, rng=rng, min_prefix_turns=args.min_prefix_turns)
        if row is None:
            continue
        row["metadata"]["dataset_name"] = args.dataset_name
        rows.append(row)
        if len(rows) >= args.max_examples:
            break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
