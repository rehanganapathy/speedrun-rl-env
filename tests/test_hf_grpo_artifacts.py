from __future__ import annotations

import json
import tempfile
from pathlib import Path
import unittest

from hmne.scripts.hf_job_train_grpo import collect_training_metrics, write_training_artifacts


class HFGRPOArtifactsTests(unittest.TestCase):
    def test_write_training_artifacts_from_stage_trainer_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            stage_dir = output_dir / "stage_1_easy"
            final_adapter = output_dir / "final_adapter"
            stage_dir.mkdir()
            final_adapter.mkdir()
            (stage_dir / "trainer_state.json").write_text(
                json.dumps(
                    {
                        "log_history": [
                            {"step": 1, "loss": 1.2, "hmne/r_combined": 0.1},
                            {"step": 2, "loss": 0.8, "hmne/r_combined": 0.3},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            rows = collect_training_metrics(output_dir)
            write_training_artifacts(output_dir, final_adapter)

            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["stage"], "stage_1_easy")
            self.assertTrue((final_adapter / "training_metrics.json").exists())
            self.assertTrue((final_adapter / "training_curves.svg").exists())


if __name__ == "__main__":
    unittest.main()
