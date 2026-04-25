from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any


class TrainingDependencyError(RuntimeError):
    pass


def filter_supported_kwargs(target: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    params = inspect.signature(target).parameters
    return {key: value for key, value in kwargs.items() if key in params}


def trainer_processing_kwargs(trainer_cls: Any, tokenizer: Any) -> dict[str, Any]:
    params = inspect.signature(trainer_cls.__init__).parameters
    if "processing_class" in params:
        return {"processing_class": tokenizer}
    if "tokenizer" in params:
        return {"tokenizer": tokenizer}
    raise TrainingDependencyError(f"Could not find tokenizer argument on trainer {trainer_cls.__name__}.")


def parse_report_to(value: str) -> list[str] | str:
    cleaned = [item.strip() for item in value.split(",") if item.strip()]
    if not cleaned or cleaned == ["none"]:
        return []
    return cleaned


def detect_precision_kwargs() -> dict[str, bool]:
    try:
        import torch
    except ImportError:
        return {}

    if not torch.cuda.is_available():
        return {}

    bf16_supported = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
    if bf16_supported:
        return {"bf16": True, "fp16": False}
    return {"bf16": False, "fp16": True}


def ensure_pad_token(tokenizer: Any) -> None:
    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token


def has_local_adapter(model_name_or_path: str) -> bool:
    path = Path(model_name_or_path)
    return path.exists() and (path / "adapter_config.json").exists()


def model_has_adapter(model: Any) -> bool:
    peft_config = getattr(model, "peft_config", None)
    if peft_config:
        return True

    active_adapters = getattr(model, "active_adapters", None)
    if callable(active_adapters):
        try:
            return bool(active_adapters())
        except TypeError:
            return False
    if active_adapters:
        return True

    return bool(getattr(model, "active_adapter", None))


def maybe_attach_lora(
    model: Any,
    fast_language_model_cls: Any,
    model_name_or_path: str,
    max_seq_length: int,
    lora_rank: int,
    lora_alpha: int,
    lora_dropout: float,
    target_modules: list[str],
    seed: int,
) -> Any:
    if has_local_adapter(model_name_or_path) or model_has_adapter(model):
        return model

    return fast_language_model_cls.get_peft_model(
        model,
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
        max_seq_length=max_seq_length,
    )


def load_model_and_tokenizer(
    fast_language_model_cls: Any,
    model_name_or_path: str,
    max_seq_length: int,
    load_in_4bit: bool,
    lora_rank: int,
    lora_alpha: int,
    lora_dropout: float,
    target_modules: list[str],
    seed: int,
) -> tuple[Any, Any]:
    model, tokenizer = fast_language_model_cls.from_pretrained(
        model_name=model_name_or_path,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
    )
    ensure_pad_token(tokenizer)
    model = maybe_attach_lora(
        model=model,
        fast_language_model_cls=fast_language_model_cls,
        model_name_or_path=model_name_or_path,
        max_seq_length=max_seq_length,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        seed=seed,
    )
    return model, tokenizer


def require_sft_stack() -> tuple[Any, Any, Any, Any]:
    try:
        from datasets import load_dataset
        from trl import SFTConfig, SFTTrainer
        from unsloth import FastLanguageModel
    except ImportError as exc:
        raise TrainingDependencyError(
            "SFT dependencies are missing. Install `datasets`, `trl`, and `unsloth` in your training environment."
        ) from exc
    return load_dataset, SFTConfig, SFTTrainer, FastLanguageModel


def require_grpo_stack() -> tuple[Any, Any, Any, Any]:
    try:
        from datasets import Dataset
        from unsloth import FastLanguageModel
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:
        raise TrainingDependencyError(
            "GRPO dependencies are missing. Install `datasets`, `trl`, and `unsloth` in your training environment."
        ) from exc
    return Dataset, GRPOConfig, GRPOTrainer, FastLanguageModel
