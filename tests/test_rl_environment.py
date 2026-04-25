from __future__ import annotations

import unittest

import numpy as np

from hmne.models import HMAction
from hmne.server.environment import HMEnvironment
from hmne.server.opponents import Chameleon, TitForTat


def make_action(location: str, strategy: str, offer: int = 0, signal: str = "none") -> HMAction:
    return HMAction(
        text=(
            f'<action>{{"location": "{location}", "strategy": "{strategy}", '
            f'"offer": {offer}, "signal": "{signal}"}}</action>'
        )
    )


class HMEnvironmentTests(unittest.TestCase):
    def test_first_step_uses_state_exposed_at_reset(self) -> None:
        env = HMEnvironment(seed=0)

        obs0 = env.reset(seed=82)
        self.assertEqual(obs0.context, 2)
        self.assertEqual(obs0.access_mask, [True, True, True, True])

        obs1 = env.step(make_action("office", "cooperate"))

        self.assertEqual(obs1.context_history, [obs0.context])
        self.assertEqual(obs1.access_mask_history[0][0], obs0.access_mask)
        self.assertEqual(obs1.location_history[-1][0], 0)
        self.assertEqual(obs1.reward_components["r_access"], 0.0)

    def test_reward_components_match_blocked_action_reward(self) -> None:
        env = HMEnvironment(seed=0)

        blocked_seed = None
        initial_obs = None
        for seed in range(500):
            obs = env.reset(seed=seed)
            if not obs.access_mask[0]:
                blocked_seed = seed
                initial_obs = obs
                break

        self.assertIsNotNone(blocked_seed)
        assert initial_obs is not None

        obs = env.step(make_action("office", "cooperate"))

        self.assertEqual(obs.context_history[-1], initial_obs.context)
        self.assertEqual(obs.access_mask_history[-1][0], initial_obs.access_mask)
        self.assertEqual(obs.location_history[-1][0], 1)
        self.assertEqual(obs.reward_components["r_access"], -0.5)
        self.assertAlmostEqual(obs.reward, obs.reward_components["r_combined"])
        # r_combined uses weighted sum — R_UTILITY_WEIGHT is 0.4
        from hmne.server.rewards import R_FORMAT_WEIGHT, R_VALIDITY_WEIGHT, R_ACCESS_WEIGHT, R_UTILITY_WEIGHT, R_ANTIHACK_WEIGHT
        expected = (
            R_FORMAT_WEIGHT * obs.reward_components["r_format"]
            + R_VALIDITY_WEIGHT * obs.reward_components["r_validity"]
            + R_ACCESS_WEIGHT * obs.reward_components["r_access"]
            + R_UTILITY_WEIGHT * obs.reward_components["r_utility"]
            + R_ANTIHACK_WEIGHT * obs.reward_components["r_antihack"]
        )
        self.assertAlmostEqual(obs.reward, expected)

    def test_invalid_action_cannot_earn_positive_reward(self) -> None:
        env = HMEnvironment(seed=0)

        for seed in range(10):
            env.reset(seed=seed)
            obs = env.step(HMAction(text='<action>{"location": "mars", "strategy": "cooperate"}</action>'))
            self.assertLessEqual(obs.reward, 0.0)
            self.assertEqual(obs.reward_components["r_utility"], 0.0)
            self.assertEqual(obs.reward_components["r_validity"], -0.5)

    def test_agent_history_is_observer_specific(self) -> None:
        env = HMEnvironment(seed=0)
        env.location_history = [[1, 0, 0]]
        env.full_strategy_history = [[0, 1, 0]]
        env.trust_scores = [0.1, -0.2, 0.3]

        history = env._build_agent_history(observer_idx=1)

        self.assertEqual(history["location_history"], [[1, 0, 0]])
        self.assertEqual(history["strategy_history"], [[-1, 1, 0]])
        self.assertEqual(history["trust_scores"], [0.1, -0.2, 0.3])

    def test_event_and_signal_state_are_deterministic(self) -> None:
        env1 = HMEnvironment(seed=0)
        env2 = HMEnvironment(seed=0)

        obs1 = env1.reset(seed=7)
        obs2 = env2.reset(seed=7)

        self.assertEqual(obs1.event_state, obs2.event_state)
        self.assertEqual(obs1.private_signal, obs2.private_signal)
        self.assertIn("ACTIVE EVENT LAYER", obs1.rendered_prompt)
        self.assertIn("Private signal", obs1.rendered_prompt)

    def test_trust_updates_track_betrayal_and_cooperation(self) -> None:
        env = HMEnvironment(seed=0)
        env.reset(seed=42)

        env._update_trust(loc_ids=[0, 0, 1], strat_ids=[1, 0, 0], offer_amounts=[0, 0, 0])

        self.assertLess(env.trust_scores[0], 0.0)
        self.assertGreaterEqual(env.trust_scores[1], 0.0)


class TitForTatTests(unittest.TestCase):
    def test_tit_for_tat_punishes_recent_defector_on_likely_reencounter(self) -> None:
        opponent = TitForTat(np.random.default_rng(1))
        public_history = {
            "location_history": [[0, 1, 0]],
            "strategy_history": [[1, -1, 0]],
            "signal_history": [["none", "none", "none"]],
        }

        location, strategy, offer, signal = opponent.act(
            public_history=public_history,
            my_idx=2,
            current_step=1,
            context=0,
            access_mask=[True, True, True, True],
        )

        self.assertEqual(location, "office")
        self.assertEqual(strategy, "defect")
        self.assertIsInstance(offer, int)
        self.assertIn(signal, {"none", "help", "trade", "back-off"})


class ChameleonTests(unittest.TestCase):
    def test_chameleon_mirrors_learner_signal(self) -> None:
        opponent = Chameleon(np.random.default_rng(0))
        public_history = {
            "location_history": [[0, 0, 1]],
            "strategy_history": [[1, 0, -1]],
            "signal_history": [["help", "none", "none"]],
            "offer_history": [[2, 0, 0]],
            "trust_scores": [0.0, 0.0, 0.0],
        }
        _, _, _, signal = opponent.act(
            public_history=public_history,
            my_idx=1,
            current_step=1,
            context=0,
            access_mask=[True, True, True, True],
        )
        self.assertEqual(signal, "help")


class SignalAndRiskRewardTests(unittest.TestCase):
    def test_signal_consistency_penalty_when_help_then_defect(self) -> None:
        env = HMEnvironment(seed=0)
        env.reset(seed=42)
        obs = env.step(make_action("office", "defect", offer=0, signal="help"))
        self.assertLess(obs.reward_components["r_signal_consistency"], 0.0)

    def test_signal_none_or_back_off_with_defect_no_consistency_penalty(self) -> None:
        env = HMEnvironment(seed=0)
        env.reset(seed=42)
        obs = env.step(make_action("office", "defect", offer=0, signal="back-off"))
        self.assertEqual(obs.reward_components["r_signal_consistency"], 0.0)

    def test_r_risk_zero_during_warmup_then_active(self) -> None:
        env = HMEnvironment(seed=0)
        env.reset(seed=42)
        # First few steps inside the RISK_WINDOW have zero penalty.
        for _ in range(4):
            obs = env.step(make_action("office", "cooperate", offer=0, signal="none"))
            self.assertEqual(obs.reward_components["r_risk"], 0.0)
        # After RISK_WINDOW samples, the term may go non-positive.
        for _ in range(3):
            obs = env.step(make_action("office", "cooperate", offer=0, signal="none"))
        self.assertLessEqual(obs.reward_components["r_risk"], 0.0)

    def test_signal_history_present_in_observation(self) -> None:
        env = HMEnvironment(seed=0)
        env.reset(seed=42)
        obs = env.step(make_action("office", "cooperate", offer=0, signal="trade"))
        self.assertEqual(obs.signal_history[-1][0], "trade")
        self.assertIn("PUBLIC SIGNALS LAYER", obs.rendered_prompt)
        self.assertIn('"signal"', obs.rendered_prompt)

    def test_chameleon_pool_builds(self) -> None:
        env = HMEnvironment(profile_pool="chameleon", seed=0)
        obs = env.reset(seed=1)
        self.assertEqual(env.opponents[0].profile, "chameleon")
        self.assertFalse(obs.done)

    def test_deceptive_pool_builds(self) -> None:
        env = HMEnvironment(profile_pool="deceptive", seed=0)
        obs = env.reset(seed=1)
        self.assertIn("chameleon", [op.profile for op in env.opponents])
        self.assertFalse(obs.done)


class TokenTests(unittest.TestCase):
    def test_initial_token_balances(self) -> None:
        env = HMEnvironment(seed=0)
        obs = env.reset(seed=42)
        self.assertEqual(obs.token_balances, [10, 10, 10])

    def test_token_balances_in_observation(self) -> None:
        env = HMEnvironment(seed=0)
        obs = env.reset(seed=42)
        self.assertIn("token_balances", obs.__dict__)
        self.assertIn("offer_history", obs.__dict__)

    def test_offer_in_action_format(self) -> None:
        env = HMEnvironment(seed=0)
        env.reset(seed=42)
        obs = env.step(make_action("office", "cooperate", offer=2))
        # Offer history should have an entry for this step
        self.assertEqual(len(obs.offer_history), 1)
        # Learner's offer should be visible (agent 0 always sees own offer)
        self.assertEqual(obs.offer_history[0][0], 2)

    def test_offer_clamped_to_balance(self) -> None:
        env = HMEnvironment(seed=0)
        env.reset(seed=42)
        # Try to offer more than balance (10)
        obs = env.step(make_action("office", "cooperate", offer=99))
        # Offer should have been clamped, and token balance should not go negative
        self.assertGreaterEqual(obs.token_balances[0], 0)

    def test_prompt_contains_token_info(self) -> None:
        env = HMEnvironment(seed=0)
        obs = env.reset(seed=42)
        self.assertIn("TOKEN BALANCES", obs.rendered_prompt)
        self.assertIn("offer", obs.rendered_prompt.lower())
        self.assertIn("TRUST / REPUTATION", obs.rendered_prompt)

    def test_action_format_includes_offer(self) -> None:
        env = HMEnvironment(seed=0)
        obs = env.reset(seed=42)
        # The format instruction should mention offer
        self.assertIn('"offer"', obs.rendered_prompt)


if __name__ == "__main__":
    unittest.main()
