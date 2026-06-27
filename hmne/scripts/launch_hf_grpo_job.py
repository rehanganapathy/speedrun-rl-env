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
    HFGRPOJobConfig,
    build_hf_grpo_job_args,
    hf_grpo_job_script_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch HMNE GRPO as a Hugging Face Job.")
    parser.add_argument("--output-repo", type=str, required=True)
    parser.add_argument(
        "--model-name-or-path",
        type=str,
        required=True,
        help="Hub model/adapter path from the completed HF SFT job, e.g. YOUR_USERNAME/hmne-qwen3-8b-sft.",
    )
    parser.add_argument("--output-dir", type=str, default="/data/outputs/hmne-grpo")
    parser.add_argument("--stage-pools", type=str, default="easy,mixed,hard,deceptive")
    parser.add_argument("--stage-steps", type=str, default="50,60,60,40")
    parser.add_argument("--num-prompts-per-stage", type=int, default=512)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--max-prompt-length", type=int, default=1024)
    parser.add_argument("--max-completion-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--random-prefix-max", type=int, default=4)
    parser.add_argument("--exploration-rate", type=float, default=0.35)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--optim", type=str, default="paged_adamw_8bit")
    parser.add_argument("--report-to", type=str, default="none")
    parser.add_argument("--save-merged-16bit", action="store_true")
    parser.add_argument("--skip-empty-stages", dest="skip_empty_stages", action="store_true", default=True)
    parser.add_argument("--no-skip-empty-stages", dest="skip_empty_stages", action="store_false")
    parser.add_argument("--hub-private", action="store_true")
    parser.add_argument("--flavor", type=str, default=DEFAULT_HF_JOB_FLAVOR)
    parser.add_argument("--image", type=str, default=DEFAULT_HF_JOB_IMAGE)
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_HF_JOB_TIMEOUT_SECONDS)
    return parser.parse_args()


def preflight_token(api: "HfApi", output_repo: str) -> None:
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit(
            "HF_TOKEN is not set in your shell.\n"
            "  Mint a write-scoped token at https://huggingface.co/settings/tokens,\n"
            "  then: export HF_TOKEN=hf_..."
        )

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
        raise SystemExit(
            f"HF_TOKEN was rejected by /api/whoami: {exc}\n"
            "  The token may be expired, revoked, or malformed."
        ) from exc

    user = info.get("name") if isinstance(info, dict) else None
    role = (info.get("auth", {}) or {}).get("accessToken", {}).get("role") if isinstance(info, dict) else None
    org_names = {o.get("name") for o in (info.get("orgs") or []) if o.get("name")} if isinstance(info, dict) else set()

    if role == "read":
        raise SystemExit("HF_TOKEN is read-only. GRPO Jobs need write access to upload the adapter.")

    namespace, sep, _ = output_repo.partition("/")
    if not sep or not namespace:
        raise SystemExit(f"--output-repo must be 'namespace/name' but got: {output_repo!r}")

    if namespace != user and namespace not in org_names:
        raise SystemExit(
            f"--output-repo namespace '{namespace}' is not your username ('{user}') "
            f"and not in your orgs ({sorted(org_names) or 'none'})."
        )

    if role == "fineGrained":
        print(f"  ! Fine-grained HF_TOKEN - make sure it has write permission for '{namespace}'.")
    print(f"OK preflight: user={user!r} role={role!r} target={output_repo!r}")


def source_archive_b64() -> str:
    repo_root = Path(__file__).resolve().parents[2]
    package_root = repo_root / "hmne"
    skip_parts = {".venv", "__pycache__", ".pytest_cache", "outputs"}
    skip_suffixes = {".pyc", ".pyo"}

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path in package_root.rglob("*.py"):
            if not path.is_file():
                continue
            relative = path.relative_to(repo_root)
            if any(part in skip_parts for part in relative.parts):
                continue
            if path.suffix in skip_suffixes:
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

    config = HFGRPOJobConfig(
        output_repo=args.output_repo,
        model_name_or_path=args.model_name_or_path,
        output_dir=args.output_dir,
        stage_pools=args.stage_pools,
        stage_steps=args.stage_steps,
        num_prompts_per_stage=args.num_prompts_per_stage,
        max_seq_length=args.max_seq_length,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        learning_rate=args.learning_rate,
        beta=args.beta,
        num_generations=args.num_generations,
        temperature=args.temperature,
        top_p=args.top_p,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        seed=args.seed,
        random_prefix_max=args.random_prefix_max,
        exploration_rate=args.exploration_rate,
        load_in_4bit=args.load_in_4bit,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        optim=args.optim,
        report_to=args.report_to,
        save_merged_16bit=args.save_merged_16bit,
        skip_empty_stages=args.skip_empty_stages,
        hub_private=args.hub_private,
    )

    script_b64 = base64.b64encode(hf_grpo_job_script_path().read_bytes()).decode()
    package_b64 = source_archive_b64()
    quoted_args = " ".join(f'"{a}"' for a in build_hf_grpo_job_args(config))
    secrets = {}
    if os.environ.get("HF_TOKEN"):
        secrets["HF_TOKEN"] = os.environ["HF_TOKEN"]

    bash_cmd = (
        # `pip install unsloth` upgrades torch to >=2.10 which defaults to a CUDA 13 wheel on PyPI,
        # which then makes bitsandbytes look for libnvJitLink.so.13 and crash. Strategy:
        #   1) Force the entire torch family onto CUDA 12.8 wheels (compatible with bnb 0.46+).
        #   2) Install latest bitsandbytes against that.
        #   3) Install unsloth + friends; pip's resolver finds torch already satisfied and
        #      leaves it alone.
        "pip install -q --upgrade --force-reinstall "
        "torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 && "
        "pip install -q --upgrade-strategy only-if-needed bitsandbytes && "
        "pip install -q --upgrade-strategy only-if-needed "
        "accelerate datasets huggingface_hub peft transformers trl unsloth && "
        "python -c \"import torch, bitsandbytes; print('torch', torch.__version__, 'cuda', torch.version.cuda); print('bnb', bitsandbytes.__version__)\" && "
        "mkdir -p /tmp/hmne_src && "
        f"echo {package_b64} | base64 -d > /tmp/hmne_src.tar.gz && "
        "tar -xzf /tmp/hmne_src.tar.gz -C /tmp/hmne_src && "
        f"echo {script_b64} | base64 -d > /tmp/hf_job_train_grpo.py && "
        f"python /tmp/hf_job_train_grpo.py --source-dir /tmp/hmne_src {quoted_args}"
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
    print(f"submitted HF job: {job_id or job}")
    if status:
        print(f"initial status: {status}")


if __name__ == "__main__":
    main()
