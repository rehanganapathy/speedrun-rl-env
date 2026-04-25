from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_HF_JOB_FLAVOR = "a100-large"
DEFAULT_HF_JOB_IMAGE = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"
DEFAULT_HF_JOB_TIMEOUT_SECONDS = 4 * 60 * 60
DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@dataclass(frozen=True)
class HFSFTJobConfig:
    dataset_repo: str
    output_repo: str
    model_name_or_path: str = "Qwen/Qwen3-8B"
    train_split: str = "train"
    valid_split: str = "validation"
    dataset_format: str = "text"
    text_column: str = "text"
    prompt_column: str = "prompt"
    completion_column: str = "completion"
    output_dir: str = "/data/outputs/hmne-sft"
    max_seq_length: int = 1536
    epochs: float = 1.0
    learning_rate: float = 2e-4
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    warmup_steps: int = 10
    logging_steps: int = 10
    seed: int = 3407
    load_in_4bit: bool = True
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    hub_private: bool = False


@dataclass(frozen=True)
class HFGRPOJobConfig:
    output_repo: str
    model_name_or_path: str = "outputs/hmne-sft"
    output_dir: str = "/data/outputs/hmne-grpo"
    stage_pools: str = "easy,mixed,hard,deceptive"
    stage_steps: str = "50,60,60,40"
    num_prompts_per_stage: int = 512
    max_seq_length: int = 1536
    max_prompt_length: int = 1024
    max_completion_length: int = 256
    learning_rate: float = 5e-6
    beta: float = 0.04
    num_generations: int = 8
    temperature: float = 0.9
    top_p: float = 0.95
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 2
    logging_steps: int = 1
    save_steps: int = 20
    seed: int = 3407
    random_prefix_max: int = 4
    exploration_rate: float = 0.35
    load_in_4bit: bool = True
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    optim: str = "paged_adamw_8bit"
    report_to: str = "none"
    save_merged_16bit: bool = False
    skip_empty_stages: bool = True
    hub_private: bool = False


def hf_job_script_path() -> Path:
    return Path(__file__).resolve().parent / "scripts" / "hf_job_train_sft.py"


def hf_grpo_job_script_path() -> Path:
    return Path(__file__).resolve().parent / "scripts" / "hf_job_train_grpo.py"


def build_hf_sft_job_args(config: HFSFTJobConfig) -> list[str]:
    args = [
        "--dataset-repo",
        config.dataset_repo,
        "--output-repo",
        config.output_repo,
        "--model-name-or-path",
        config.model_name_or_path,
        "--train-split",
        config.train_split,
        "--dataset-format",
        config.dataset_format,
        "--text-column",
        config.text_column,
        "--prompt-column",
        config.prompt_column,
        "--completion-column",
        config.completion_column,
        "--output-dir",
        config.output_dir,
        "--max-seq-length",
        str(config.max_seq_length),
        "--epochs",
        str(config.epochs),
        "--learning-rate",
        str(config.learning_rate),
        "--per-device-train-batch-size",
        str(config.per_device_train_batch_size),
        "--gradient-accumulation-steps",
        str(config.gradient_accumulation_steps),
        "--warmup-steps",
        str(config.warmup_steps),
        "--logging-steps",
        str(config.logging_steps),
        "--seed",
        str(config.seed),
        "--lora-rank",
        str(config.lora_rank),
        "--lora-alpha",
        str(config.lora_alpha),
        "--lora-dropout",
        str(config.lora_dropout),
    ]

    if config.valid_split:
        args.extend(["--valid-split", config.valid_split])
    if config.load_in_4bit:
        args.append("--load-in-4bit")
    else:
        args.append("--no-load-in-4bit")
    if config.hub_private:
        args.append("--hub-private")

    return args


def build_hf_grpo_job_args(config: HFGRPOJobConfig) -> list[str]:
    args = [
        "--output-repo",
        config.output_repo,
        "--model-name-or-path",
        config.model_name_or_path,
        "--output-dir",
        config.output_dir,
        "--stage-pools",
        config.stage_pools,
        "--stage-steps",
        config.stage_steps,
        "--num-prompts-per-stage",
        str(config.num_prompts_per_stage),
        "--max-seq-length",
        str(config.max_seq_length),
        "--max-prompt-length",
        str(config.max_prompt_length),
        "--max-completion-length",
        str(config.max_completion_length),
        "--learning-rate",
        str(config.learning_rate),
        "--beta",
        str(config.beta),
        "--num-generations",
        str(config.num_generations),
        "--temperature",
        str(config.temperature),
        "--top-p",
        str(config.top_p),
        "--per-device-train-batch-size",
        str(config.per_device_train_batch_size),
        "--gradient-accumulation-steps",
        str(config.gradient_accumulation_steps),
        "--logging-steps",
        str(config.logging_steps),
        "--save-steps",
        str(config.save_steps),
        "--seed",
        str(config.seed),
        "--random-prefix-max",
        str(config.random_prefix_max),
        "--exploration-rate",
        str(config.exploration_rate),
        "--lora-rank",
        str(config.lora_rank),
        "--lora-alpha",
        str(config.lora_alpha),
        "--lora-dropout",
        str(config.lora_dropout),
        "--optim",
        config.optim,
        "--report-to",
        config.report_to,
    ]

    if config.load_in_4bit:
        args.append("--load-in-4bit")
    else:
        args.append("--no-load-in-4bit")
    if config.save_merged_16bit:
        args.append("--save-merged-16bit")
    if config.skip_empty_stages:
        args.append("--skip-empty-stages")
    else:
        args.append("--no-skip-empty-stages")
    if config.hub_private:
        args.append("--hub-private")

    return args
