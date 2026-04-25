from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hmne.grpo_data import PromptDatasetConfig, evaluate_completion, generate_prompt_rows, summarize_reward_batch
from hmne.training import (
    TrainingDependencyError,
    detect_precision_kwargs,
    filter_supported_kwargs,
    load_model_and_tokenizer,
    parse_report_to,
    require_grpo_stack,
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
DEFAULT_STAGE_POOLS = ["easy", "mixed", "hard", "deceptive"]
DEFAULT_STAGE_STEPS = [50, 60, 60, 40]


def parse_csv_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_csv_strings(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run staged GRPO training for HMNE.")
    parser.add_argument("--model-name-or-path", type=str, default="outputs/hmne-sft")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/hmne-grpo"))
    parser.add_argument("--stage-pools", type=str, default=",".join(DEFAULT_STAGE_POOLS))
    parser.add_argument("--stage-steps", type=str, default=",".join(str(step) for step in DEFAULT_STAGE_STEPS))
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
    return parser.parse_args()


def build_reward_function(max_timesteps: int):
    def reward_func(
        prompts,
        completions,
        episode_seed,
        profile_pool,
        prefix_actions,
        log_metric=None,
        **kwargs,
    ):
        results = []
        for prompt, completion, seed, pool, prefix in zip(prompts, completions, episode_seed, profile_pool, prefix_actions):
            result = evaluate_completion(
                prompt=prompt,
                completion=completion,
                profile_pool=pool,
                episode_seed=int(seed),
                prefix_actions=list(prefix),
                max_timesteps=max_timesteps,
                verify_prompt=True,
            )
            results.append(result)

        if log_metric is not None:
            for name, value in summarize_reward_batch(results).items():
                log_metric(name, value)

        return [result["reward"] for result in results]

    return reward_func


def stage_specs(args: argparse.Namespace) -> list[tuple[str, int]]:
    pools = parse_csv_strings(args.stage_pools)
    steps = parse_csv_ints(args.stage_steps)
    if len(pools) != len(steps):
        raise SystemExit("`--stage-pools` and `--stage-steps` must have the same length.")
    return list(zip(pools, steps))


def stage_dataset(dataset_cls: Any, args: argparse.Namespace, profile_pool: str, stage_seed: int):
    rows = generate_prompt_rows(
        num_examples=args.num_prompts_per_stage,
        seed=stage_seed,
        profile_pool=profile_pool,
        config=PromptDatasetConfig(
            max_timesteps=20,
            random_prefix_max=args.random_prefix_max,
            exploration_rate=args.exploration_rate,
        ),
    )
    return dataset_cls.from_list(rows)


def main() -> None:
    args = parse_args()

    try:
        Dataset, GRPOConfig, GRPOTrainer, FastLanguageModel = require_grpo_stack()
    except TrainingDependencyError as exc:
        raise SystemExit(str(exc)) from exc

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

    reward_func = build_reward_function(max_timesteps=20)
    stages = stage_specs(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for stage_index, (profile_pool, max_steps) in enumerate(stages):
        if args.skip_empty_stages and max_steps <= 0:
            continue

        stage_seed = args.seed + stage_index
        train_dataset = stage_dataset(Dataset, args, profile_pool, stage_seed)
        stage_dir = args.output_dir / f"stage_{stage_index + 1}_{profile_pool}"
        stage_dir.mkdir(parents=True, exist_ok=True)

        config_kwargs = {
            "output_dir": str(stage_dir),
            "learning_rate": args.learning_rate,
            "beta": args.beta,
            "num_generations": args.num_generations,
            "max_steps": max_steps,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "logging_steps": args.logging_steps,
            "save_steps": args.save_steps,
            "optim": args.optim,
            "seed": stage_seed,
            "report_to": parse_report_to(args.report_to),
            "remove_unused_columns": False,
            "max_prompt_length": args.max_prompt_length,
            "max_completion_length": args.max_completion_length,
            "temperature": args.temperature,
            "top_p": args.top_p,
        }
        config_kwargs.update(detect_precision_kwargs())
        training_args = GRPOConfig(**filter_supported_kwargs(GRPOConfig, config_kwargs))

        trainer = GRPOTrainer(
            model=model,
            reward_funcs=reward_func,
            train_dataset=train_dataset,
            args=training_args,
            **trainer_processing_kwargs(GRPOTrainer, tokenizer),
        )
        trainer.train()
        trainer.save_model(str(stage_dir))
        tokenizer.save_pretrained(str(stage_dir))
        model = trainer.model

    final_dir = args.output_dir / "final_adapter"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    if args.save_merged_16bit and hasattr(model, "save_pretrained_merged"):
        merged_dir = args.output_dir / "merged_16bit"
        merged_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")

    print(f"finished staged GRPO training and saved final adapter to {final_dir}")


if __name__ == "__main__":
    main()
