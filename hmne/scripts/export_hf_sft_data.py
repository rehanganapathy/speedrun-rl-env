from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hmne.hf_sft import (
    blend_auxiliary_rows,
    read_jsonl,
    rows_to_autotrain_text,
    split_rows,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export HMNE SFT data into Hugging Face AutoTrain JSONL format.")
    parser.add_argument(
        "--source-jsonl",
        type=Path,
        default=Path("hmne/data/sft_warmup.jsonl"),
        help="Primary HMNE prompt/completion JSONL.",
    )
    parser.add_argument(
        "--bridge-jsonl",
        type=Path,
        default=None,
        help="Optional auxiliary prompt/completion JSONL, such as CaSiNo bridge data.",
    )
    parser.add_argument(
        "--bridge-fraction",
        type=float,
        default=0.0,
        help="Target auxiliary fraction in the final blended dataset. Example: 0.2 keeps about 20%% auxiliary rows.",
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

    primary_rows = rows_to_autotrain_text(read_jsonl(args.source_jsonl))
    final_rows = list(primary_rows)

    if args.bridge_jsonl is not None and args.bridge_fraction > 0.0:
        bridge_rows = rows_to_autotrain_text(read_jsonl(args.bridge_jsonl))
        final_rows = blend_auxiliary_rows(
            primary_rows=primary_rows,
            auxiliary_rows=bridge_rows,
            auxiliary_fraction=args.bridge_fraction,
            seed=args.seed,
        )

    train_rows, validation_rows = split_rows(final_rows, train_ratio=args.train_ratio, seed=args.seed)
    write_jsonl(train_rows, args.out_dir / "train.jsonl")
    write_jsonl(validation_rows, args.out_dir / "validation.jsonl")

    print(f"wrote {len(train_rows)} rows to {args.out_dir / 'train.jsonl'}")
    print(f"wrote {len(validation_rows)} rows to {args.out_dir / 'validation.jsonl'}")
    if args.bridge_jsonl is not None and args.bridge_fraction > 0.0:
        print(
            f"blended {len(final_rows)} total rows from {args.source_jsonl.name} "
            f"and {args.bridge_jsonl.name} at bridge_fraction={args.bridge_fraction:.2f}"
        )


if __name__ == "__main__":
    main()
