from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hmne.training import (
    TrainingDependencyError,
    detect_precision_kwargs,
    filter_supported_kwargs,
    load_model_and_tokenizer,
    parse_report_to,
    require_sft_stack,
    trainer_processing_kwargs,
)

DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SFT warmup for HMNE.")
    parser.add_argument("--dataset", type=Path, default=Path("hmne/data/sft_warmup.jsonl"))
    parser.add_argument("--model-name-or-path", type=str, default="unsloth/Llama-3.2-3B-Instruct")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/hmne-sft"))
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-strategy", type=str, default="epoch")
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--report-to", type=str, default="none")
    parser.add_argument("--save-merged-16bit", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        load_dataset, SFTConfig, SFTTrainer, FastLanguageModel = require_sft_stack()
    except TrainingDependencyError as exc:
        raise SystemExit(str(exc)) from exc

    dataset = load_dataset("json", data_files=str(args.dataset), split="train")
    keep_columns = {"prompt", "completion"}
    remove_columns = [column for column in dataset.column_names if column not in keep_columns]
    if remove_columns:
        dataset = dataset.remove_columns(remove_columns)

    model, tokenizer = load_model_and_tokenizer(
        fast_language_model_cls=FastLanguageModel,
        model_name_or_path=args.model_name_or_path,
        max_seq_length=args.max_seq_length,
        load_in_4bit=args.load_in_4bit,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=DEFAULT_TARGET_MODULES,
        seed=args.seed,
    )

    config_kwargs = {
        "output_dir": str(args.output_dir),
        "num_train_epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "warmup_steps": args.warmup_steps,
        "logging_steps": args.logging_steps,
        "save_strategy": args.save_strategy,
        "save_steps": args.save_steps,
        "optim": "adamw_8bit",
        "seed": args.seed,
        "report_to": parse_report_to(args.report_to),
        "max_seq_length": args.max_seq_length,
    }
    config_kwargs.update(detect_precision_kwargs())
    training_args = SFTConfig(**filter_supported_kwargs(SFTConfig, config_kwargs))

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        **trainer_processing_kwargs(SFTTrainer, tokenizer),
    )
    trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    if args.save_merged_16bit and hasattr(model, "save_pretrained_merged"):
        merged_dir = args.output_dir / "merged_16bit"
        merged_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")

    print(f"trained SFT adapter on {dataset.num_rows} examples and saved to {args.output_dir}")


if __name__ == "__main__":
    main()
