from __future__ import annotations

import argparse
import base64
import io
import os
from pathlib import Path
import sys
import tarfile

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hmne.hf_jobs import (
    DEFAULT_HF_JOB_FLAVOR,
    DEFAULT_HF_JOB_IMAGE,
    DEFAULT_HF_JOB_TIMEOUT_SECONDS,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch HMNE GRPO evaluation as a Hugging Face Job.")
    parser.add_argument("--adapter-path", type=str, required=True)
    parser.add_argument("--output-repo", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="/data/outputs/hmne-eval")
    parser.add_argument("--pools", type=str, default="easy,mixed,hard,deceptive")
    parser.add_argument("--seeds", type=str, default="3407,3408,3409")
    parser.add_argument("--max-timesteps", type=int, default=20)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument(
        "--flavor",
        type=str,
        default="a10g-large",
        help=(
            "HF Jobs GPU flavor. Eval is inference-only; a10g-large (24 GB) fits an "
            "8B 4-bit adapter and is what we currently get scheduled on consistently. "
            f"(Training default {DEFAULT_HF_JOB_FLAVOR} is overkill for inference.)"
        ),
    )
    parser.add_argument("--image", type=str, default=DEFAULT_HF_JOB_IMAGE)
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_HF_JOB_TIMEOUT_SECONDS)
    return parser.parse_args()


def preflight_token(api: "HfApi", output_repo: str) -> None:
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is not set in your shell.")

    try:
        info = api.whoami()
    except Exception as exc:
        msg = str(exc)
        if "rate limit" in msg.lower() or "429" in msg:
            print(
                f"  ! /api/whoami rate-limited; skipping preflight namespace check.\n"
                f"  ! (raw error: {exc})"
            )
            return
        raise
    user = info.get("name") if isinstance(info, dict) else None
    role = (info.get("auth", {}) or {}).get("accessToken", {}).get("role") if isinstance(info, dict) else None
    org_names = {o.get("name") for o in (info.get("orgs") or []) if o.get("name")} if isinstance(info, dict) else set()

    if role == "read":
        raise SystemExit("HF_TOKEN is read-only. Evaluation Jobs need write access to upload artifacts.")

    namespace, sep, _ = output_repo.partition("/")
    if not sep or not namespace:
        raise SystemExit(f"--output-repo must be 'namespace/name' but got: {output_repo!r}")
    if namespace != user and namespace not in org_names:
        raise SystemExit(
            f"--output-repo namespace '{namespace}' is not your username ('{user}') "
            f"and not in your orgs ({sorted(org_names) or 'none'})."
        )

    print(f"OK preflight: user={user!r} role={role!r} target={output_repo!r}")


def source_archive_b64() -> str:
    repo_root = Path(__file__).resolve().parents[2]
    package_root = repo_root / "hmne"
    skip_parts = {".venv", "__pycache__", ".pytest_cache", "outputs"}

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path in package_root.rglob("*.py"):
            if not path.is_file():
                continue
            relative = path.relative_to(repo_root)
            if any(part in skip_parts for part in relative.parts):
                continue
            archive.add(path, arcname=str(relative))
    return base64.b64encode(buffer.getvalue()).decode()


def main() -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit("Missing dependency: install `huggingface_hub` locally to launch HF Jobs.") from exc

    args = parse_args()
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    preflight_token(api, args.output_repo)

    script_path = Path(__file__).resolve().parent / "hf_job_evaluate_grpo.py"
    script_b64 = base64.b64encode(script_path.read_bytes()).decode()
    package_b64 = source_archive_b64()
    cli_args = [
        "--adapter-path",
        args.adapter_path,
        "--output-repo",
        args.output_repo,
        "--out-dir",
        args.out_dir,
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
        "--load-in-4bit" if args.load_in_4bit else "--no-load-in-4bit",
    ]
    quoted_args = " ".join(f'"{arg}"' for arg in cli_args)
    secrets = {"HF_TOKEN": os.environ["HF_TOKEN"]}

    bash_cmd = (
        # Same torch/bnb pin as the GRPO launcher. `pip install unsloth` would otherwise pull
        # torch 2.11+cu130 and break bitsandbytes (libnvJitLink.so.13 missing).
        "pip install -q --upgrade --force-reinstall "
        "torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 && "
        "pip install -q --upgrade-strategy only-if-needed bitsandbytes && "
        "pip install -q --upgrade-strategy only-if-needed "
        "accelerate datasets huggingface_hub matplotlib peft transformers trl unsloth && "
        "python -c \"import torch, bitsandbytes; print('torch', torch.__version__, 'cuda', torch.version.cuda); print('bnb', bitsandbytes.__version__)\" && "
        "mkdir -p /tmp/hmne_src && "
        f"echo {package_b64} | base64 -d > /tmp/hmne_src.tar.gz && "
        "tar -xzf /tmp/hmne_src.tar.gz -C /tmp/hmne_src && "
        f"echo {script_b64} | base64 -d > /tmp/hf_job_evaluate_grpo.py && "
        f"python /tmp/hf_job_evaluate_grpo.py --source-dir /tmp/hmne_src {quoted_args}"
    )

    job = api.run_job(
        image=args.image,
        command=["bash", "-c", bash_cmd],
        flavor=args.flavor,
        timeout=args.timeout_seconds,
        secrets=secrets,
    )

    job_id = getattr(job, "id", None)
    status = getattr(job, "status", None)
    print(f"submitted HF eval job: {job_id or job}")
    if status:
        print(f"initial status: {status}")


if __name__ == "__main__":
    main()
