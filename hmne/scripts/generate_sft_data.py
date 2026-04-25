from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hmne.sft_data import SFTTeacherConfig, generate_sft_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate SFT data for HMNE.")
    parser.add_argument("--num-examples", type=int, default=200, help="Number of JSONL rows to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed for dataset generation.")
    parser.add_argument(
        "--profile-pools",
        type=str,
        default="easy,mixed,hard",
        help="Comma-separated opponent pools to cycle through.",
    )
    parser.add_argument(
        "--rollout-horizon",
        type=int,
        default=3,
        help="How many steps to score with rollout-search labels.",
    )
    parser.add_argument(
        "--discount",
        type=float,
        default=0.95,
        help="Discount factor used during candidate action scoring.",
    )
    parser.add_argument(
        "--random-prefix-max",
        type=int,
        default=4,
        help="Maximum random warmup steps before collecting labels from an episode.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "sft_warmup.jsonl",
        help="Output JSONL path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    config = SFTTeacherConfig(
        rollout_horizon=args.rollout_horizon,
        discount=args.discount,
        random_prefix_max=args.random_prefix_max,
    )
    profile_pools = [pool.strip() for pool in args.profile_pools.split(",") if pool.strip()]
    rows = generate_sft_rows(
        num_examples=args.num_examples,
        seed=args.seed,
        profile_pools=profile_pools,
        config=config,
    )

    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    print(f"wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
