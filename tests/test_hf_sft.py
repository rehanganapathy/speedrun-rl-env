from __future__ import annotations

import unittest
import random

from hmne.hf_sft import (
    blend_auxiliary_rows,
    build_casino_bridge_row,
    rows_to_autotrain_text,
    split_rows,
)


class HFSFTTests(unittest.TestCase):
    def test_rows_to_autotrain_text_uses_prompt_completion(self) -> None:
        rows = rows_to_autotrain_text(
            [
                {
                    "prompt": "Observation: choose wisely.",
                    "completion": "<action>{\"location\": \"gym\", \"strategy\": \"cooperate\"}</action>",
                }
            ]
        )
        self.assertEqual(len(rows), 1)
        self.assertIn("Observation: choose wisely.", rows[0]["text"])
        self.assertIn("<action>", rows[0]["text"])

    def test_split_rows_keeps_validation_non_empty(self) -> None:
        train_rows, validation_rows = split_rows([{"text": str(i)} for i in range(5)], train_ratio=0.9, seed=7)
        self.assertEqual(len(train_rows) + len(validation_rows), 5)
        self.assertGreaterEqual(len(validation_rows), 1)

    def test_blend_auxiliary_rows_caps_to_available(self) -> None:
        primary = [{"text": f"p{i}"} for i in range(4)]
        auxiliary = [{"text": f"a{i}"} for i in range(2)]
        blended = blend_auxiliary_rows(primary, auxiliary, auxiliary_fraction=0.4, seed=3)
        self.assertEqual(len(blended), 6)

    def test_build_casino_bridge_row(self) -> None:
        sample = {
            "chat_logs": [
                {"text": "Hi there, what matters most to you?", "id": "agent_a"},
                {"text": "I really need firewood for cooking tonight.", "id": "agent_b"},
                {"text": "I can probably share water if that helps.", "id": "agent_a"},
                {"text": "Without firewood my group cannot prepare dinner.", "id": "agent_b"},
                {"text": "Maybe we can trade some extra food for it.", "id": "agent_a"},
                {"text": "That could work if I still leave with enough firewood.", "id": "agent_b"},
            ],
            "participant_info": {
                "agent_a": {
                    "value2issue": {"High": "Food", "Medium": "Water", "Low": "Firewood"},
                },
                "agent_b": {
                    "value2issue": {"High": "Firewood", "Medium": "Food", "Low": "Water"},
                },
            },
        }

        row = build_casino_bridge_row(sample, rng=random.Random(1), min_prefix_turns=4)
        self.assertIsNotNone(row)
        assert row is not None
        self.assertIn("Dialogue so far", row["prompt"])
        self.assertIn("Firewood", row["completion"])
        self.assertEqual(row["metadata"]["top_priority"], "Firewood")


if __name__ == "__main__":
    unittest.main()
