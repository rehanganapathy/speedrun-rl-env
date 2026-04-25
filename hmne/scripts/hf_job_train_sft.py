# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "accelerate",
#   "bitsandbytes",
#   "datasets",
#   "huggingface_hub",
#   "peft",
#   "torch",
#   "transformers",
#   "trl",
# ]
# ///
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HMNE SFT on Hugging Face Jobs with a self-contained UV script.")
    parser.add_argument("--dataset-repo", type=str, required=True, help="HF dataset repo containing train/validation data.")
    parser.add_argument("--train-split", type=str, default="train")
    parser.add_argument("--valid-split", type=str, default="validation")
    parser.add_argument(
        "--dataset-format",
        choices=["text", "prompt_completion"],
        default="text",
        help="Dataset schema. 'text' expects one formatted text column; 'prompt_completion' expects prompt/completion columns.",
    )
    parser.add_argument("--text-column", type=str, default="text")
    parser.add_argument("--prompt-column", type=str, default="prompt")
    parser.add_argument("--completion-column", type=str, default="completion")
    parser.add_argument("--model-name-or-path", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--output-repo", type=str, required=True, help="HF model repo to upload the adapter to.")
    parser.add_argument("--output-dir", type=Path, default=Path("/data/outputs/hmne-sft"))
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
    return parser.parse_args()


def parse_processing_kwargs(trainer_cls: Any, tokenizer: Any) -> dict[str, Any]:
    params = inspect.signature(trainer_cls.__init__).parameters
    if "processing_class" in params:
        return {"processing_class": tokenizer}
    if "tokenizer" in params:
        return {"tokenizer": tokenizer}
    raise RuntimeError(f"Could not find tokenizer argument on trainer {trainer_cls.__name__}.")


def detect_precision(torch_module: Any) -> dict[str, bool]:
    if not torch_module.cuda.is_available():
        return {}
    bf16_supported = getattr(torch_module.cuda, "is_bf16_supported", lambda: False)()
    if bf16_supported:
        return {"bf16": True, "fp16": False}
    return {"bf16": False, "fp16": True}


def ensure_pad_token(tokenizer: Any) -> None:
    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token


def prompt_completion_to_text(example: dict[str, Any], prompt_column: str, completion_column: str) -> dict[str, str]:
    prompt = str(example[prompt_column]).rstrip()
    completion = str(example[completion_column]).lstrip()
    return {"text": prompt + "\n" + completion}


def prepare_datasets(args: argparse.Namespace, load_dataset_fn: Any) -> tuple[Any, Any | None]:
    dataset_dict = load_dataset_fn(args.dataset_repo)
    train_dataset = dataset_dict[args.train_split]
    valid_dataset = dataset_dict[args.valid_split] if args.valid_split and args.valid_split in dataset_dict else None

    if args.dataset_format == "prompt_completion":
        train_dataset = train_dataset.map(
            prompt_completion_to_text,
            fn_kwargs={
                "prompt_column": args.prompt_column,
                "completion_column": args.completion_column,
            },
        )
        if valid_dataset is not None:
            valid_dataset = valid_dataset.map(
                prompt_completion_to_text,
                fn_kwargs={
                    "prompt_column": args.prompt_column,
                    "completion_column": args.completion_column,
                },
            )
        columns_to_keep = {"text"}
        for dataset in [train_dataset, valid_dataset]:
            if dataset is None:
                continue
            remove_columns = [column for column in dataset.column_names if column not in columns_to_keep]
            if remove_columns:
                dataset = dataset.remove_columns(remove_columns)
            if dataset is train_dataset:
                train_dataset = dataset
            else:
                valid_dataset = dataset
        text_column = "text"
    else:
        text_column = args.text_column

    return train_dataset, valid_dataset, text_column


def write_model_card(args: argparse.Namespace, output_dir: Path, train_count: int, valid_count: int) -> None:
    readme = output_dir / "README.md"
    content = (
        f"# HMNE SFT Adapter\n\n"
        f"- Base model: `{args.model_name_or_path}`\n"
        f"- Dataset repo: `{args.dataset_repo}`\n"
        f"- Train split: `{args.train_split}` ({train_count} rows)\n"
        f"- Validation split: `{args.valid_split}` ({valid_count} rows)\n"
        f"- Dataset format: `{args.dataset_format}`\n"
        f"- Max sequence length: `{args.max_seq_length}`\n"
        f"- Epochs: `{args.epochs}`\n"
        f"- Learning rate: `{args.learning_rate}`\n"
        f"- Batch size: `{args.per_device_train_batch_size}`\n"
        f"- Gradient accumulation: `{args.gradient_accumulation_steps}`\n"
    )
    readme.write_text(content, encoding="utf-8")


def _try_upload(api: Any, repo_id: str, output_dir: Path, private: bool, commit_message: str) -> None:
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(output_dir),
        commit_message=commit_message,
    )


def _rescue_repo_id(api: Any) -> str | None:
    """Build a personal-namespace rescue repo id, or None if even whoami fails."""
    import time
    try:
        info = api.whoami()
    except Exception as exc:
        print(f"  ! whoami() failed; cannot construct rescue target: {exc}")
        return None
    user = info.get("name") if isinstance(info, dict) else None
    if not user:
        return None
    return f"{user}/hmne-sft-rescue-{int(time.time())}"


def upload_outputs(args: argparse.Namespace, output_dir: Path) -> None:
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)

    primary_url = f"https://huggingface.co/{args.output_repo}"
    try:
        _try_upload(api, args.output_repo, output_dir, args.hub_private, "Upload HMNE SFT adapter")
        print(f"OK uploaded adapter to {primary_url}")
        return
    except HfHubHTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status not in (401, 403):
            raise
        print(
            f"  ! Primary upload to {args.output_repo} failed with HTTP {status}.\n"
            f"  ! Cause: token has no write access to that namespace.\n"
            f"  ! Attempting rescue upload to your personal namespace..."
        )

    rescue_id = _rescue_repo_id(api)
    if rescue_id is None:
        raise SystemExit(
            "Rescue upload aborted: HF_TOKEN cannot identify a user namespace. "
            "The trained adapter is at "
            f"{output_dir} inside the job container but cannot be persisted. "
            "Re-run with a write-scoped HF_TOKEN."
        )

    rescue_url = f"https://huggingface.co/{rescue_id}"
    try:
        _try_upload(api, rescue_id, output_dir, True, "Rescue upload after primary destination 401/403")
    except HfHubHTTPError as exc:
        raise SystemExit(
            f"Rescue upload to {rescue_id} also failed: {exc}. "
            "The token likely lacks write scope entirely. "
            "Mint a write-scoped token at https://huggingface.co/settings/tokens and re-run."
        ) from exc

    print(
        "RESCUE successful. The adapter was saved to a private rescue repo:\n"
        f"  rescue:  {rescue_url}\n"
        f"  intended: {primary_url}\n"
        "To migrate it to the intended destination once your token has write access:\n"
        f"  huggingface-cli repo move {rescue_id} {args.output_repo}\n"
        "Or re-upload from the rescue repo with a write-scoped token."
    )


def main() -> None:
    args = parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    precision_kwargs = detect_precision(torch)
    compute_dtype = torch.bfloat16 if precision_kwargs.get("bf16") else torch.float16

    bnb_config = None
    if args.load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    tokenizer.model_max_length = args.max_seq_length
    ensure_pad_token(tokenizer)

    model_kwargs: dict[str, Any] = {
        "device_map": "auto",
    }
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config
    else:
        model_kwargs["torch_dtype"] = compute_dtype

    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **model_kwargs)

    train_dataset, valid_dataset, text_column = prepare_datasets(args, load_dataset)

    peft_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    training_kwargs = {
        "output_dir": str(args.output_dir),
        "dataset_text_field": text_column,
        "num_train_epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "warmup_steps": args.warmup_steps,
        "logging_steps": args.logging_steps,
        "save_strategy": "epoch",
        "eval_strategy": "epoch" if valid_dataset is not None else "no",
        "save_total_limit": 2,
        "optim": "paged_adamw_8bit" if args.load_in_4bit else "adamw_torch",
        "report_to": [],
        "seed": args.seed,
    }
    training_kwargs.update(precision_kwargs)
    training_args = SFTConfig(**training_kwargs)

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        args=training_args,
        peft_config=peft_config,
        **parse_processing_kwargs(SFTTrainer, tokenizer),
    )
    trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    write_model_card(
        args=args,
        output_dir=args.output_dir,
        train_count=train_dataset.num_rows,
        valid_count=valid_dataset.num_rows if valid_dataset is not None else 0,
    )
    upload_outputs(args, args.output_dir)

    summary = {
        "output_repo": args.output_repo,
        "train_rows": train_dataset.num_rows,
        "valid_rows": valid_dataset.num_rows if valid_dataset is not None else 0,
        "output_dir": str(args.output_dir),
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
