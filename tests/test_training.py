from __future__ import annotations

import unittest

from hmne.training import maybe_attach_lora, model_has_adapter


class DummyFastLanguageModel:
    called = False

    @classmethod
    def get_peft_model(cls, model, **kwargs):
        cls.called = True
        return {"model": model, "kwargs": kwargs}


class TrainingHelperTests(unittest.TestCase):
    def test_model_has_adapter_detects_peft_config(self) -> None:
        model = type("Model", (), {"peft_config": {"default": object()}})()

        self.assertTrue(model_has_adapter(model))

    def test_maybe_attach_lora_skips_loaded_hub_adapter(self) -> None:
        DummyFastLanguageModel.called = False
        model = type("Model", (), {"peft_config": {"default": object()}})()

        result = maybe_attach_lora(
            model=model,
            fast_language_model_cls=DummyFastLanguageModel,
            model_name_or_path="Rehangmu1710/hmne-qwen3-8b-sft",
            max_seq_length=1536,
            lora_rank=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=["q_proj"],
            seed=3407,
        )

        self.assertIs(result, model)
        self.assertFalse(DummyFastLanguageModel.called)

    def test_maybe_attach_lora_attaches_for_base_model(self) -> None:
        DummyFastLanguageModel.called = False
        model = object()

        result = maybe_attach_lora(
            model=model,
            fast_language_model_cls=DummyFastLanguageModel,
            model_name_or_path="Qwen/Qwen3-8B",
            max_seq_length=1536,
            lora_rank=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=["q_proj"],
            seed=3407,
        )

        self.assertTrue(DummyFastLanguageModel.called)
        self.assertEqual(result["model"], model)
        self.assertEqual(result["kwargs"]["r"], 16)


if __name__ == "__main__":
    unittest.main()
