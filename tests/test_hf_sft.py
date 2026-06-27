from __future__ import annotations

import unittest

from hmne.hf_sft import (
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


if __name__ == "__main__":
    unittest.main()
