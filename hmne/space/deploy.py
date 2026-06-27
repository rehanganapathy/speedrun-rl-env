"""Deploy the HMNE OpenEnv server to a Hugging Face Space.

Stages a minimal server bundle into a temp directory and uploads it via
`huggingface_hub.upload_folder`. The Space lives at
`https://huggingface.co/spaces/<username>/<space_name>`.

Usage:
    export HF_TOKEN=hf_...
    python hmne/space/deploy.py --username YOUR_USER --space-name hmne

The Space is created if it doesn't exist (private by default; pass
`--public` to make it world-readable).

Re-running the script overwrites tracked files but leaves the Space's
build cache intact, so subsequent deploys take seconds.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SPACE_DIR = Path(__file__).resolve().parent
HMNE_PKG = REPO_ROOT / "hmne"

# Files copied from `hmne/space/` into the Space root.
ROOT_FILES = ["README.md", "Dockerfile", "requirements.txt", ".dockerignore"]

# Server-side hmne package files. Training-side modules (sft_data, grpo_data,
# hf_jobs, hf_sft, training) are intentionally excluded — they are not needed
# at inference time and pull heavy ML deps the Space doesn't install.
PKG_FILES = [
    "__init__.py",
    "models.py",
    "client.py",
]
SERVER_FILES = [
    "__init__.py",
    "app.py",
    "environment.py",
    "action_parser.py",
    "context.py",
    "curriculum.py",
    "events.py",
    "heuristic_agent.py",
    "model_agent.py",
    "opponents.py",
    "payoffs.py",
    "prompt_template.py",
    "rewards.py",
]
STATIC_FILES = [
    "play.html",
]


def stage(target: Path) -> None:
    """Copy the server bundle into `target` with the layout the Dockerfile expects."""
    for name in ROOT_FILES:
        src = SPACE_DIR / name
        if not src.exists():
            raise SystemExit(f"missing required file: {src}")
        shutil.copy2(src, target / name)

    pkg_dst = target / "hmne"
    pkg_dst.mkdir(parents=True, exist_ok=True)
    for name in PKG_FILES:
        shutil.copy2(HMNE_PKG / name, pkg_dst / name)

    server_dst = pkg_dst / "server"
    server_dst.mkdir(parents=True, exist_ok=True)
    for name in SERVER_FILES:
        shutil.copy2(HMNE_PKG / "server" / name, server_dst / name)

    static_dst = server_dst / "static"
    static_dst.mkdir(parents=True, exist_ok=True)
    for name in STATIC_FILES:
        shutil.copy2(HMNE_PKG / "server" / "static" / name, static_dst / name)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--username", required=True, help="Your Hugging Face username or org name.")
    p.add_argument("--space-name", default="hmne", help="Space repo name (default: hmne).")
    p.add_argument("--public", action="store_true", help="Make the Space public (default: private).")
    p.add_argument(
        "--token",
        default=None,
        help="HF token. Defaults to env $HF_TOKEN or the cached huggingface-cli login.",
    )
    p.add_argument("--dry-run", action="store_true", help="Stage files but do not upload.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit("install huggingface_hub: `pip install huggingface_hub`") from exc

    repo_id = f"{args.username}/{args.space_name}"

    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        stage(staging)
        files = sorted(p.relative_to(staging).as_posix() for p in staging.rglob("*") if p.is_file())
        print(f"Staged {len(files)} files in {staging}:")
        for f in files:
            print(f"  {f}")

        if args.dry_run:
            print("\n--dry-run set; not uploading.")
            return

        api = HfApi(token=args.token)
        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="docker",
            private=not args.public,
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=str(staging),
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy HMNE OpenEnv server",
        )
        print(f"\nDeployed: https://huggingface.co/spaces/{repo_id}")
        print(f"API URL:  https://{args.username}-{args.space_name}.hf.space")


if __name__ == "__main__":
    sys.exit(main())
