# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "accelerate",
#   "datasets",
#   "huggingface_hub",
#   "matplotlib",
#   "peft",
#   "torch",
#   "transformers",
#   "trl",
#   "unsloth",
# ]
# ///
from __future__ import annotations

import argparse
import os
from pathlib import Path
import runpy
import sys
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HMNE GRPO evaluation on Hugging Face Jobs.")
    parser.add_argument("--source-dir", type=Path, default=Path("/tmp/hmne_src"))
    parser.add_argument("--adapter-path", type=str, required=True)
    parser.add_argument("--output-repo", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/data/outputs/hmne-eval"))
    parser.add_argument("--pools", type=str, default="easy,mixed,hard,deceptive")
    parser.add_argument("--seeds", type=str, default="3407,3408,3409")
    parser.add_argument("--max-timesteps", type=int, default=20)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--load-in-4bit", action="store_true", default=False)
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    return parser.parse_args()


def eval_argv(args: argparse.Namespace) -> list[str]:
    argv = [
        "evaluate_grpo.py",
        "--adapter-path",
        args.adapter_path,
        "--include-adapter",
        "--pools",
        args.pools,
        "--seeds",
        args.seeds,
        "--max-timesteps",
        str(args.max_timesteps),
        "--max-seq-length",
        str(args.max_seq_length),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--out-dir",
        str(args.out_dir),
    ]
    argv.append("--load-in-4bit" if args.load_in_4bit else "--no-load-in-4bit")
    return argv


def upload_outputs(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=args.output_repo, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=args.output_repo,
        repo_type="model",
        folder_path=str(args.out_dir),
        path_in_repo="eval",
        commit_message="Upload HMNE GRPO evaluation artifacts",
    )
    print(f"OK uploaded evaluation artifacts to https://huggingface.co/{args.output_repo}/tree/main/eval")


def main() -> None:
    args = parse_args()
    eval_script = args.source_dir / "hmne" / "scripts" / "evaluate_grpo.py"
    if not eval_script.exists():
        raise SystemExit(f"HMNE source archive did not contain {eval_script}")

    sys.path.insert(0, str(args.source_dir))
    previous_argv = sys.argv[:]
    try:
        sys.argv = eval_argv(args)
        runpy.run_path(str(eval_script), run_name="__main__")
    finally:
        sys.argv = previous_argv

    upload_outputs(args)


if __name__ == "__main__":
    main()
