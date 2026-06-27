from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hmne.hf_jobs import (
    DEFAULT_HF_JOB_FLAVOR,
    DEFAULT_HF_JOB_IMAGE,
    DEFAULT_HF_JOB_TIMEOUT_SECONDS,
    HFSFTJobConfig,
    build_hf_sft_job_args,
    hf_job_script_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch HMNE SFT as a Hugging Face Job.")
    parser.add_argument("--dataset-repo", type=str, required=True)
    parser.add_argument("--output-repo", type=str, required=True)
    parser.add_argument("--model-name-or-path", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--train-split", type=str, default="train")
    parser.add_argument("--valid-split", type=str, default="validation")
    parser.add_argument("--dataset-format", choices=["text", "prompt_completion"], default="text")
    parser.add_argument("--text-column", type=str, default="text")
    parser.add_argument("--prompt-column", type=str, default="prompt")
    parser.add_argument("--completion-column", type=str, default="completion")
    parser.add_argument("--output-dir", type=str, default="/data/outputs/hmne-sft")
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--per-device-train-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--hub-private", action="store_true")
    parser.add_argument("--flavor", type=str, default=DEFAULT_HF_JOB_FLAVOR)
    parser.add_argument("--image", type=str, default=DEFAULT_HF_JOB_IMAGE)
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_HF_JOB_TIMEOUT_SECONDS)
    return parser.parse_args()


def preflight_token(api: "HfApi", output_repo: str) -> None:
    """Verify HF_TOKEN exists, has write scope, and can write to output_repo's namespace.

    Fail loudly *here* rather than 17 minutes later inside the job.
    """
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit(
            "HF_TOKEN is not set in your shell.\n"
            "  Mint a write-scoped token at https://huggingface.co/settings/tokens (permission: Write),\n"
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
            "  The token may be expired, revoked, or malformed. Re-mint at "
            "https://huggingface.co/settings/tokens"
        ) from exc

    user = info.get("name") if isinstance(info, dict) else None
    role = (info.get("auth", {}) or {}).get("accessToken", {}).get("role") if isinstance(info, dict) else None
    org_names = {o.get("name") for o in (info.get("orgs") or []) if o.get("name")} if isinstance(info, dict) else set()

    if role == "read":
        raise SystemExit(
            "HF_TOKEN is read-only. The job needs to push the trained adapter to the Hub.\n"
            "  Mint a *write*-scoped token at https://huggingface.co/settings/tokens and re-run."
        )

    namespace, sep, _ = output_repo.partition("/")
    if not sep or not namespace:
        raise SystemExit(f"--output-repo must be 'namespace/name' but got: {output_repo!r}")

    if namespace != user and namespace not in org_names:
        raise SystemExit(
            f"--output-repo namespace '{namespace}' is not your username ('{user}') "
            f"and not in your orgs ({sorted(org_names) or 'none'}). "
            "The job will fail to create that repo. "
            "Use a namespace you can write to (typically your username)."
        )

    if role == "fineGrained":
        print(
            f"  ! Fine-grained HF_TOKEN — make sure it has write permission for '{namespace}'. "
            "The job will fail at upload time if not."
        )
    print(f"OK preflight: user={user!r} role={role!r} target={output_repo!r}")


def main() -> None:
    import base64

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: install `huggingface_hub` locally to launch HF Jobs."
        ) from exc

    args = parse_args()
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    preflight_token(api, args.output_repo)
    config = HFSFTJobConfig(
        dataset_repo=args.dataset_repo,
        output_repo=args.output_repo,
        model_name_or_path=args.model_name_or_path,
        train_split=args.train_split,
        valid_split=args.valid_split,
        dataset_format=args.dataset_format,
        text_column=args.text_column,
        prompt_column=args.prompt_column,
        completion_column=args.completion_column,
        output_dir=args.output_dir,
        max_seq_length=args.max_seq_length,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_steps=args.warmup_steps,
        logging_steps=args.logging_steps,
        seed=args.seed,
        load_in_4bit=args.load_in_4bit,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        hub_private=args.hub_private,
    )

    script_args = build_hf_sft_job_args(config)
    secrets = {}
    if os.environ.get("HF_TOKEN"):
        secrets["HF_TOKEN"] = os.environ["HF_TOKEN"]

    script_b64 = base64.b64encode(hf_job_script_path().read_bytes()).decode()
    quoted_args = " ".join(f'"{a}"' for a in script_args)
    bash_cmd = (
        "pip install -q accelerate bitsandbytes datasets huggingface_hub peft trl && "
        f"echo {script_b64} | base64 -d > /tmp/train_sft.py && "
        f"python /tmp/train_sft.py {quoted_args}"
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
