from __future__ import annotations

import unittest

from hmne.hf_jobs import (
    HFGRPOJobConfig,
    HFSFTJobConfig,
    build_hf_grpo_job_args,
    build_hf_sft_job_args,
    hf_grpo_job_script_path,
    hf_job_script_path,
)


class HFJobsTests(unittest.TestCase):
    def test_build_hf_sft_job_args_text_dataset(self) -> None:
        config = HFSFTJobConfig(dataset_repo="user/hmne-sft-v1", output_repo="user/hmne-qwen3-8b-sft")
        args = build_hf_sft_job_args(config)

        self.assertIn("--dataset-repo", args)
        self.assertIn("user/hmne-sft-v1", args)
        self.assertIn("--dataset-format", args)
        self.assertIn("text", args)
        self.assertIn("--load-in-4bit", args)

    def test_build_hf_sft_job_args_default_model_is_qwen3_8b(self) -> None:
        config = HFSFTJobConfig(dataset_repo="user/hmne-sft-v1", output_repo="user/hmne-qwen3-8b-sft")
        args = build_hf_sft_job_args(config)

        self.assertIn("--model-name-or-path", args)
        self.assertIn("Qwen/Qwen3-8B", args)

    def test_build_hf_sft_job_args_prompt_completion(self) -> None:
        config = HFSFTJobConfig(
            dataset_repo="user/hmne-pc",
            output_repo="user/hmne-qwen3-8b-sft",
            dataset_format="prompt_completion",
            load_in_4bit=False,
            hub_private=True,
        )
        args = build_hf_sft_job_args(config)

        self.assertIn("prompt_completion", args)
        self.assertIn("--no-load-in-4bit", args)
        self.assertIn("--hub-private", args)

    def test_hf_job_script_path_points_to_uv_script(self) -> None:
        path = hf_job_script_path()
        self.assertEqual(path.name, "hf_job_train_sft.py")
        self.assertTrue(str(path).endswith("hmne/scripts/hf_job_train_sft.py"))

    def test_build_hf_grpo_job_args_default_curriculum(self) -> None:
        config = HFGRPOJobConfig(output_repo="user/hmne-qwen3-8b-grpo")
        args = build_hf_grpo_job_args(config)

        self.assertIn("--output-repo", args)
        self.assertIn("user/hmne-qwen3-8b-grpo", args)
        self.assertIn("--stage-pools", args)
        self.assertIn("easy,mixed,hard,deceptive", args)
        self.assertIn("--stage-steps", args)
        self.assertIn("50,60,60,40", args)
        self.assertIn("--load-in-4bit", args)
        self.assertIn("--skip-empty-stages", args)
        self.assertIn("--optim", args)
        self.assertIn("paged_adamw_8bit", args)

    def test_build_hf_grpo_job_args_flags(self) -> None:
        config = HFGRPOJobConfig(
            output_repo="user/hmne-qwen3-8b-grpo",
            load_in_4bit=False,
            save_merged_16bit=True,
            skip_empty_stages=False,
            hub_private=True,
        )
        args = build_hf_grpo_job_args(config)

        self.assertIn("--no-load-in-4bit", args)
        self.assertIn("--save-merged-16bit", args)
        self.assertIn("--no-skip-empty-stages", args)
        self.assertIn("--hub-private", args)

    def test_hf_grpo_job_script_path_points_to_uv_script(self) -> None:
        path = hf_grpo_job_script_path()
        self.assertEqual(path.name, "hf_job_train_grpo.py")
        self.assertTrue(str(path).endswith("hmne/scripts/hf_job_train_grpo.py"))


if __name__ == "__main__":
    unittest.main()
