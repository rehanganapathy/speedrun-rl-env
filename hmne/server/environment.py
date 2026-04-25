from __future__ import annotations

import uuid
from collections import defaultdict

import numpy as np

from hmne.models import HMAction, HMObservation, HMState
from hmne.server.action_parser import parse_action
from hmne.server.context import AccessShockEngine, ContextEngine, CONTEXT_MODIFIERS
from hmne.server.events import EventEngine
from hmne.server.opponents import ScriptedOpponent, TitForTat, build_opponents
from hmne.server.payoffs import LOCATIONS, LOCATION_TO_ID, SOLO_REWARDS, pair_payoff, trio_payoff
from hmne.server.prompt_template import render_observation
from hmne.server.rewards import compute_step_rewards

INITIAL_TOKENS = 10
TOKEN_END_VALUE = 0.3


class HMEnvironment:
    def __init__(self, max_timesteps: int = 20, profile_pool: str = "mixed", seed: int | None = None) -> None:
        self.max_timesteps = max_timesteps
        self.profile_pool = profile_pool
        self.base_seed = seed
        self.rng = np.random.default_rng(seed)

        self.context_engine = ContextEngine(self.rng)
        self.shock_engine = AccessShockEngine(self.rng)
        self.event_engine = EventEngine(seed)

        self.episode_id = ""
        self.step_count = 0
        self.context = 0

        self.learner_weights = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float32)
        self.opponents: list[ScriptedOpponent] = []

        self.location_history: list[list[int]] = []
        self.strategy_history: list[list[int]] = []
        self.full_strategy_history: list[list[int]] = []
        self.reward_vec_history: list[list[float]] = []
        self.reward_components_history: list[dict[str, float]] = []
        self.context_history: list[int] = []
        self.access_mask_history: list[list[list[bool]]] = []
        self.offer_history: list[list[int]] = []
        self.full_offer_history: list[list[int]] = []
        self.signal_history: list[list[str]] = []
        self.full_signal_history: list[list[str]] = []
        self.event_history: list[dict[str, object]] = []
        self.trust_scores: list[float] = [0.0, 0.0, 0.0]
        self.trust_history: list[list[float]] = []
        self.utility_history: list[float] = []

        self.current_access_masks: list[list[bool]] = [[True] * 4 for _ in range(3)]
        self.token_balances: list[int] = [INITIAL_TOKENS] * 3

    def reset(self, seed: int | None = None) -> HMObservation:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.context_engine = ContextEngine(self.rng)
            self.shock_engine = AccessShockEngine(self.rng)
            self.event_engine = EventEngine(seed)

        self.episode_id = str(uuid.uuid4())
        self.step_count = 0
        self.context = self.context_engine.sample_initial_context()
        self.event_engine.reset(seed if seed is not None else self.base_seed, self.context)

        self.learner_weights = self.rng.dirichlet(np.array([1.0, 1.0, 1.0], dtype=np.float32)).astype(np.float32)
        self.opponents = build_opponents(self.profile_pool, self.rng)

        self.location_history = []
        self.strategy_history = []
        self.full_strategy_history = []
        self.reward_vec_history = []
        self.reward_components_history = []
        self.context_history = []
        self.access_mask_history = []
        self.offer_history = []
        self.full_offer_history = []
        self.signal_history = []
        self.full_signal_history = []
        self.event_history = []
        self.trust_scores = [0.0, 0.0, 0.0]
        self.trust_history = []
        self.utility_history = []

        self.token_balances = [INITIAL_TOKENS] * 3
        for opp in self.opponents:
            opp.token_balance = INITIAL_TOKENS

        self.shock_engine.reset(n_agents=3)
        self.current_access_masks = self.shock_engine.step_masks(self.context, n_agents=3)

        obs = self._build_observation(reward=0.0, reward_components=self._zero_reward_components())
        obs.rendered_prompt = render_observation(obs)
        return obs

    def step(self, action: HMAction) -> HMObservation:
        if self.step_count >= self.max_timesteps:
            obs = self._build_observation(0.0, self._zero_reward_components())
            obs.done = True
            obs.rendered_prompt = render_observation(obs)
            return obs

        active_context = self.context
        active_access_masks = [mask[:] for mask in self.current_access_masks]
        active_event = self.event_engine.snapshot()

        parsed, flags = parse_action(action.text)
        learner_loc = parsed["location"]
        learner_strategy = parsed["strategy"]
        learner_offer = int(parsed.get("offer", 0))
        learner_signal = str(parsed.get("signal", "none"))

        learner_offer = max(0, min(learner_offer, self.token_balances[0]))

        access_ok = active_access_masks[0][LOCATION_TO_ID[learner_loc]]
        if not access_ok:
            learner_loc = "home"

        actions: list[tuple[str, str, int, str]] = [
            (learner_loc, learner_strategy, learner_offer, learner_signal),
        ]

        for i, opp in enumerate(self.opponents, start=1):
            public_history = self._build_agent_history(observer_idx=i)
            opp_loc, opp_strat, opp_offer, opp_signal = opp.act(
                public_history=public_history,
                my_idx=i,
                current_step=self.step_count,
                context=active_context,
                access_mask=active_access_masks[i],
            )
            if not active_access_masks[i][LOCATION_TO_ID[opp_loc]]:
                opp_loc = "home"
            opp_offer = max(0, min(opp_offer, self.token_balances[i]))
            actions.append((opp_loc, opp_strat, opp_offer, opp_signal))

        loc_ids = [LOCATION_TO_ID[a[0]] for a in actions]
        strat_ids = [0 if a[1] == "cooperate" else 1 for a in actions]
        offer_amounts = [a[2] for a in actions]
        signals = [a[3] for a in actions]

        rewards = self._resolve_rewards(loc_ids, strat_ids, context=active_context)
        self._resolve_token_transfers(loc_ids, strat_ids, offer_amounts)

        # Partial observability: only own strategy and co-located others are
        # visible. Signals are PUBLIC (broadcast), so they are always visible.
        visible_strats = []
        visible_offers = []
        for i in range(3):
            if i == 0 or loc_ids[i] == loc_ids[0]:
                visible_strats.append(strat_ids[i])
                visible_offers.append(offer_amounts[i])
            else:
                visible_strats.append(-1)
                visible_offers.append(-1)

        self.location_history.append(loc_ids)
        self.strategy_history.append(visible_strats)
        self.full_strategy_history.append(strat_ids[:])
        self.reward_vec_history.append(rewards[0].tolist())
        self.context_history.append(active_context)
        self.access_mask_history.append([m[:] for m in active_access_masks])
        self.offer_history.append(visible_offers)
        self.full_offer_history.append(offer_amounts[:])
        self.signal_history.append(signals[:])
        self.full_signal_history.append(signals[:])
        self.event_history.append(active_event)
        self._update_trust(loc_ids, strat_ids, offer_amounts)
        self.trust_history.append(self.trust_scores[:])

        utility = float(np.dot(self.learner_weights, rewards[0]))

        is_final_step = (self.step_count + 1) >= self.max_timesteps
        if is_final_step:
            utility += TOKEN_END_VALUE * self.token_balances[0]

        self.utility_history.append(utility)

        reward_components = compute_step_rewards(
            action_text=action.text,
            reward_flags=flags,
            access_ok=access_ok,
            utility=utility,
            signal=learner_signal,
            strategy=learner_strategy,
            utility_history=self.utility_history,
        )

        self.reward_components_history.append(reward_components.copy())
        self.step_count += 1

        if self.step_count < self.max_timesteps:
            self.context = self.context_engine.next_context(active_context)
            self.current_access_masks = self.shock_engine.step_masks(self.context, n_agents=3)
            self.event_engine.advance_after_step(self.context)

        obs = self._build_observation(reward=reward_components["r_combined"], reward_components=reward_components)
        obs.done = self.step_count >= self.max_timesteps
        obs.rendered_prompt = render_observation(obs)
        return obs

    @property
    def state(self) -> HMState:
        return HMState(
            episode_id=self.episode_id,
            step_count=self.step_count,
            opponent_weights=[op.weights.tolist() for op in self.opponents],
            opponent_profiles=[op.profile for op in self.opponents],
            metadata={
                "context": self.context,
                "token_balances": self.token_balances[:],
                "event_state": self.event_engine.snapshot(),
                "trust_scores": self.trust_scores[:],
                "signal_history": [row[:] for row in self.signal_history],
            },
        )

    def _resolve_token_transfers(self, loc_ids: list[int], strat_ids: list[int], offer_amounts: list[int]) -> None:
        """Resolve token transfers based on offers and cooperation.

        Rules:
        - For each agent who made an offer > 0 at a location:
          - Count co-located agents who cooperated (excluding the offerer)
          - If n_coop > 0: split the offer equally among cooperators (floor division)
          - If n_coop == 0: offerer keeps tokens
        - Defectors at a location never receive tokens
        - The offerer's own strategy doesn't affect payout (can defect and still pay)
        """
        groups: dict[int, list[int]] = defaultdict(list)
        for idx, loc_id in enumerate(loc_ids):
            groups[loc_id].append(idx)

        for loc_id, agents in groups.items():
            if len(agents) < 2:
                continue

            for offerer_idx in agents:
                offer = offer_amounts[offerer_idx]
                if offer <= 0:
                    continue

                cooperators = [a for a in agents if a != offerer_idx and strat_ids[a] == 0]
                if not cooperators:
                    continue

                per_cooperator = offer // len(cooperators)
                total_paid = per_cooperator * len(cooperators)

                if per_cooperator > 0:
                    for coop_idx in cooperators:
                        self.token_balances[coop_idx] += per_cooperator
                    self.token_balances[offerer_idx] -= total_paid

                    for i, opp in enumerate(self.opponents, start=1):
                        opp.token_balance = self.token_balances[i]

                    for coop_idx in cooperators:
                        if coop_idx > 0:
                            opp = self.opponents[coop_idx - 1]
                            if isinstance(opp, TitForTat):
                                opp._last_received_offer = per_cooperator

    def _update_trust(self, loc_ids: list[int], strat_ids: list[int], offer_amounts: list[int]) -> None:
        deltas = [0.0, 0.0, 0.0]
        groups: dict[int, list[int]] = defaultdict(list)
        for idx, loc_id in enumerate(loc_ids):
            groups[loc_id].append(idx)

        for agents in groups.values():
            if len(agents) < 2:
                continue

            cooperators = [idx for idx in agents if strat_ids[idx] == 0]
            defectors = [idx for idx in agents if strat_ids[idx] == 1]

            for idx in cooperators:
                deltas[idx] += 0.06 * (len(cooperators) - 1)
                if offer_amounts[idx] > 0:
                    deltas[idx] += 0.04

            for idx in defectors:
                deltas[idx] -= 0.10
                if cooperators:
                    deltas[idx] -= 0.10

            for idx in agents:
                if offer_amounts[idx] > 0 and cooperators:
                    deltas[idx] += 0.03

        self.trust_scores = [float(np.clip(score + delta, -1.0, 1.0)) for score, delta in zip(self.trust_scores, deltas)]

    def _resolve_rewards(self, loc_ids: list[int], strat_ids: list[int], context: int) -> list[np.ndarray]:
        groups: dict[int, list[int]] = defaultdict(list)
        for idx, loc_id in enumerate(loc_ids):
            groups[loc_id].append(idx)

        out = [np.zeros(3, dtype=np.float32) for _ in range(3)]
        mod = CONTEXT_MODIFIERS[context]

        for loc_id, agents in groups.items():
            loc = LOCATIONS[loc_id]
            event_mod = self.event_engine.modifier_for(loc)
            if len(agents) == 1:
                out[agents[0]] = SOLO_REWARDS[loc] * mod * event_mod
                continue

            if len(agents) == 2:
                a, b = agents
                ra, rb = pair_payoff(loc, strat_ids[a], strat_ids[b])
                out[a] = ra * mod * event_mod
                out[b] = rb * mod * event_mod
                continue

            n_coop = sum(1 for i in agents if strat_ids[i] == 0)
            for i in agents:
                am_i_coop = strat_ids[i] == 0
                out[i] = trio_payoff(loc, n_coop, am_i_coop) * mod * event_mod

        return out

    def _build_agent_history(self, observer_idx: int) -> dict[str, list[list[int]]]:
        observed_strategy_history: list[list[int]] = []
        for locs, full_strats in zip(self.location_history, self.full_strategy_history):
            observer_loc = locs[observer_idx]
            observed_strategy_history.append(
                [
                    strat if agent_idx == observer_idx or locs[agent_idx] == observer_loc else -1
                    for agent_idx, strat in enumerate(full_strats)
                ]
            )
        return {
            "location_history": [row[:] for row in self.location_history],
            "strategy_history": observed_strategy_history,
            "trust_scores": self.trust_scores[:],
            "event_state": self.event_engine.snapshot(),
            "signal_history": [row[:] for row in self.signal_history],
            "offer_history": [row[:] for row in self.full_offer_history],
        }

    def _zero_reward_components(self) -> dict[str, float]:
        return {
            "r_format": 0.0,
            "r_validity": 0.0,
            "r_access": 0.0,
            "r_utility": 0.0,
            "r_antihack": 0.0,
            "r_risk": 0.0,
            "r_signal_consistency": 0.0,
            "r_combined": 0.0,
        }

    def _build_observation(self, reward: float, reward_components: dict[str, float]) -> HMObservation:
        obs = HMObservation(
            own_weights=self.learner_weights.tolist(),
            location_history=[row[:] for row in self.location_history],
            strategy_history=[row[:] for row in self.strategy_history],
            reward_vec_history=[row[:] for row in self.reward_vec_history],
            context=self.context,
            context_history=self.context_history[:],
            access_mask=self.current_access_masks[0][:],
            access_mask_history=[[row[:] for row in step] for step in self.access_mask_history],
            timestep=self.step_count,
            max_timesteps=self.max_timesteps,
            token_balances=self.token_balances[:],
            offer_history=[row[:] for row in self.offer_history],
            signal_history=[row[:] for row in self.signal_history],
            event_state=self.event_engine.snapshot(),
            event_history=[event.copy() for event in self.event_history],
            private_signal=self.event_engine.current_signal,
            trust_scores=self.trust_scores[:],
            trust_history=[row[:] for row in self.trust_history],
            done=self.step_count >= self.max_timesteps,
            reward=reward,
            reward_components=reward_components,
        )
        # non-schema helper for rendering latest utilities in recent history
        obs.reward_components_history = [c.copy() for c in self.reward_components_history]  # type: ignore[attr-defined]
        return obs
