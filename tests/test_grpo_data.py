from __future__ import annotations

import unittest

from hmne.grpo_data import PromptDatasetConfig, evaluate_completion, generate_prompt_rows, replay_prompt_state
from hmne.scripts.train_grpo import build_reward_function


class GRPODataTests(unittest.TestCase):
    def test_generate_prompt_rows_are_replayable(self) -> None:
        rows = generate_prompt_rows(
            num_examples=3,
            seed=5,
            profile_pool="easy",
            config=PromptDatasetConfig(random_prefix_max=1, exploration_rate=0.0),
        )

        self.assertEqual(len(rows), 3)
        for row in rows:
            env, obs = replay_prompt_state(
                profile_pool=row["profile_pool"],
                episode_seed=row["episode_seed"],
                prefix_actions=row["prefix_actions"],
            )
            self.assertEqual(obs.rendered_prompt, row["prompt"])
            self.assertEqual(obs.timestep, row["timestep"])
            self.assertEqual(obs.event_state, row["event_state"])
            self.assertEqual(obs.trust_scores, row["trust_scores"])

    def test_evaluate_completion_returns_reward_components(self) -> None:
        row = generate_prompt_rows(
            num_examples=1,
            seed=17,
            profile_pool="mixed",
            config=PromptDatasetConfig(random_prefix_max=0, exploration_rate=0.0),
        )[0]

        result = evaluate_completion(
            prompt=row["prompt"],
            completion='<action>{"location": "home", "strategy": "cooperate"}</action>',
            profile_pool=row["profile_pool"],
            episode_seed=row["episode_seed"],
            prefix_actions=row["prefix_actions"],
        )

        self.assertIn("reward", result)
        self.assertIn("reward_components", result)
        self.assertIn("r_combined", result["reward_components"])
        self.assertIn("event_state", result)
        self.assertIn("trust_scores", result)
        self.assertIsInstance(result["reward"], float)

    def test_reward_function_replays_prompt_and_logs_metrics(self) -> None:
        row = generate_prompt_rows(
            num_examples=1,
            seed=23,
            profile_pool="hard",
            config=PromptDatasetConfig(random_prefix_max=1, exploration_rate=0.0),
        )[0]
        logged: dict[str, float] = {}
        reward_func = build_reward_function(max_timesteps=20)

        rewards = reward_func(
            prompts=[row["prompt"]],
            completions=['<action>{"location": "home", "strategy": "cooperate", "offer": 0}</action>'],
            episode_seed=[row["episode_seed"]],
            profile_pool=[row["profile_pool"]],
            prefix_actions=[row["prefix_actions"]],
            log_metric=logged.__setitem__,
        )

        self.assertEqual(len(rewards), 1)
        self.assertIsInstance(rewards[0], float)
        self.assertIn("hmne/r_combined", logged)
        self.assertIn("hmne/format_failure_rate", logged)
        self.assertIn("hmne/active_event_rate", logged)
        self.assertIn("hmne/mean_trust_agent0", logged)


if __name__ == "__main__":
    unittest.main()
