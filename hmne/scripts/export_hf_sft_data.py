from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hmne.hf_sft import (
    read_jsonl,
    rows_to_autotrain_text,
    split_rows,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export HMNE SFT JSONL into the train/validation layout the HF SFT job expects."
    )
    parser.add_argument(
        "--source-jsonl",
        type=Path,
        default=Path("hmne/data/sft_warmup.jsonl"),
        help="Primary HMNE prompt/completion JSONL.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.9,
        help="Fraction of rows to place in train.jsonl.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("hf_autotrain_data"),
        help="Directory where train.jsonl and validation.jsonl will be written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    rows = rows_to_autotrain_text(read_jsonl(args.source_jsonl))
    train_rows, validation_rows = split_rows(rows, train_ratio=args.train_ratio, seed=args.seed)
    write_jsonl(train_rows, args.out_dir / "train.jsonl")
    write_jsonl(validation_rows, args.out_dir / "validation.jsonl")

    print(f"wrote {len(train_rows)} rows to {args.out_dir / 'train.jsonl'}")
    print(f"wrote {len(validation_rows)} rows to {args.out_dir / 'validation.jsonl'}")


if __name__ == "__main__":
    main()
