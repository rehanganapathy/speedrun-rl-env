from __future__ import annotations

from typing import Protocol

from hmne.models import HMObservation
from hmne.server.heuristic_agent import HeuristicAgent


class Policy(Protocol):
    name: str

    def choose(self, obs: HMObservation) -> str:
        ...


class HeuristicPolicy:
    name = "heuristic"

    def __init__(self) -> None:
        self.agent = HeuristicAgent()

    def choose(self, obs: HMObservation) -> str:
        return self.agent.choose(obs)


class AdapterPolicy:
    def __init__(self, adapter_path: str, max_seq_length: int, max_new_tokens: int, load_in_4bit: bool) -> None:
        import torch
        from unsloth import FastLanguageModel

        self.name = adapter_path.rstrip("/").split("/")[-1]
        self.max_new_tokens = max_new_tokens
        self.torch = torch
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=adapter_path,
            max_seq_length=max_seq_length,
            load_in_4bit=load_in_4bit,
        )
        FastLanguageModel.for_inference(self.model)

    def choose(self, obs: HMObservation) -> str:
        inputs = self.tokenizer(obs.rendered_prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        completion_ids = output_ids[0, inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
