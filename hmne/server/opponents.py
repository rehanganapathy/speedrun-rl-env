from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from hmne.server.context import CONTEXT_MODIFIERS
from hmne.server.payoffs import LOCATIONS, SOLO_REWARDS


def _event_id(public_history: dict[str, Any]) -> str:
    event_state = public_history.get("event_state") or {}
    return str(event_state.get("id", "none"))


def _trust(public_history: dict[str, Any], agent_idx: int) -> float:
    scores = public_history.get("trust_scores") or [0.0, 0.0, 0.0]
    if agent_idx >= len(scores):
        return 0.0
    return float(scores[agent_idx])


def _last_signal(public_history: dict[str, Any], agent_idx: int) -> str:
    """Return the signal `agent_idx` broadcast on the most recent step, or "none"."""
    signal_history = public_history.get("signal_history") or []
    if not signal_history:
        return "none"
    last = signal_history[-1]
    if agent_idx >= len(last):
        return "none"
    raw = last[agent_idx]
    return raw if isinstance(raw, str) else "none"


@dataclass
class ScriptedOpponent:
    weights: np.ndarray
    profile: str
    rng: np.random.Generator
    token_balance: int = 10

    def expected_solo_utility(self, context: int, access_mask: list[bool]) -> list[tuple[str, float]]:
        mod = CONTEXT_MODIFIERS[context]
        scored: list[tuple[str, float]] = []
        for loc in LOCATIONS:
            i = LOCATIONS.index(loc)
            if not access_mask[i]:
                continue
            value = float(np.dot(self.weights, SOLO_REWARDS[loc] * mod))
            scored.append((loc, value))
        scored.sort(key=lambda x: (x[1], -ord(x[0][0])), reverse=True)
        return scored

    def choose_fallback_location(self, context: int, access_mask: list[bool]) -> str:
        scored = self.expected_solo_utility(context, access_mask)
        if not scored:
            return "home"
        # fixed lexical tie-break order office < home < gym < social
        order = {"office": 0, "home": 1, "gym": 2, "social": 3}
        best_val = max(x[1] for x in scored)
        cands = [x[0] for x in scored if x[1] == best_val]
        cands.sort(key=lambda x: order[x])
        return cands[0]

    def act(
        self,
        public_history: dict[str, Any],
        my_idx: int,
        current_step: int,
        context: int,
        access_mask: list[bool],
    ) -> tuple[str, str, int, str]:
        raise NotImplementedError


class GreedyMoney(ScriptedOpponent):
    def __init__(self, rng: np.random.Generator) -> None:
        super().__init__(weights=np.array([0.7, 0.15, 0.15], dtype=np.float32), profile="greedy_money", rng=rng)

    def act(
        self,
        public_history: dict[str, Any],
        my_idx: int,
        current_step: int,
        context: int,
        access_mask: list[bool],
    ) -> tuple[str, str, int, str]:
        location = self.choose_fallback_location(context, access_mask)
        if _event_id(public_history) in {"layoffs", "market_rally"} and access_mask[LOCATIONS.index("office")]:
            location = "office"

        learner_trust = _trust(public_history, 0)
        learner_signal = _last_signal(public_history, 0)

        # Greedy is opportunistic: a "trade" signal from the learner is read as
        # a willingness to be exploited; a "back-off" reads as weakness.
        defect_probability = 0.9 if learner_trust < -0.25 else 0.75
        if learner_signal == "trade":
            defect_probability = min(0.95, defect_probability + 0.10)
        elif learner_signal == "back-off":
            defect_probability = min(0.95, defect_probability + 0.05)
        strategy = "defect" if self.rng.random() < defect_probability else "cooperate"

        offer_probability = 0.2 if learner_trust > 0.25 else 0.08
        offer = 1 if self.token_balance > 0 and self.rng.random() < offer_probability else 0
        offer = min(offer, self.token_balance)
        # Greedy mostly stays silent; occasionally bluffs "trade" to draw a coop.
        my_signal = "trade" if self.rng.random() < 0.10 else "none"
        return location, strategy, offer, my_signal


class Coordinator(ScriptedOpponent):
    def __init__(self, rng: np.random.Generator, partner_idx: int = 2) -> None:
        super().__init__(weights=np.array([0.3, 0.3, 0.4], dtype=np.float32), profile="coordinator", rng=rng)
        self.partner_idx = partner_idx

    def act(
        self,
        public_history: dict[str, Any],
        my_idx: int,
        current_step: int,
        context: int,
        access_mask: list[bool],
    ) -> tuple[str, str, int, str]:
        location = None
        following_partner = False
        partner_trust = _trust(public_history, self.partner_idx)
        learner_signal = _last_signal(public_history, 0)

        # An honest "help" or "trade" signal makes the coordinator more willing
        # to peel off and meet the learner instead of its partner.
        partner_follow_prob = 0.8 if partner_trust >= -0.1 else 0.45
        if learner_signal in {"help", "trade"}:
            partner_follow_prob *= 0.6

        if current_step > 0 and self.rng.random() < partner_follow_prob:
            prev = public_history["location_history"][current_step - 1][self.partner_idx]
            partner_loc = LOCATIONS[prev]
            if access_mask[LOCATIONS.index(partner_loc)]:
                location = partner_loc
                following_partner = True

        if location is None and learner_signal in {"help", "trade"} and current_step > 0:
            # Try to meet the learner where they were last seen.
            learner_prev = public_history["location_history"][current_step - 1][0]
            learner_loc = LOCATIONS[learner_prev]
            if access_mask[LOCATIONS.index(learner_loc)]:
                location = learner_loc
                following_partner = False

        if location is None and _event_id(public_history) == "festival" and access_mask[LOCATIONS.index("social")]:
            location = "social"
        if location is None:
            choices = [loc for i, loc in enumerate(LOCATIONS) if access_mask[i]]
            location = self.rng.choice(choices) if choices else "home"

        target_here = current_step > 0 and public_history["location_history"][current_step - 1][self.partner_idx] == LOCATIONS.index(location)
        learner_trust = _trust(public_history, 0)
        strategy = "cooperate" if target_here and learner_trust > -0.5 else "defect"
        if learner_signal == "back-off" and not following_partner:
            strategy = "defect"

        offer = 0
        if following_partner and self.token_balance > 0:
            max_offer = 4 if learner_trust > 0.25 else 3
            offer = min(int(self.rng.integers(1, max_offer + 1)), self.token_balance)

        # Coordinator broadcasts its intent so the partner (and learner) can
        # converge: "trade" when offering, "help" when following the partner
        # without an offer, otherwise silent.
        if offer > 0:
            my_signal = "trade"
        elif following_partner:
            my_signal = "help"
        else:
            my_signal = "none"
        return location, strategy, offer, my_signal


class TitForTat(ScriptedOpponent):
    def __init__(self, rng: np.random.Generator) -> None:
        super().__init__(weights=np.array([0.4, 0.3, 0.3], dtype=np.float32), profile="tit_for_tat", rng=rng)
        self._last_received_offer: int = 0

    def recent_defectors(self, public_history: dict[str, Any], my_idx: int, current_step: int) -> set[int]:
        defectors: set[int] = set()
        start = max(0, current_step - 3)
        for t in range(start, current_step):
            my_loc = public_history["location_history"][t][my_idx]
            for agent_idx, strat in enumerate(public_history["strategy_history"][t]):
                if agent_idx == my_idx:
                    continue
                if public_history["location_history"][t][agent_idx] != my_loc:
                    continue
                if strat == 1:
                    defectors.add(agent_idx)
        return defectors

    def act(
        self,
        public_history: dict[str, Any],
        my_idx: int,
        current_step: int,
        context: int,
        access_mask: list[bool],
    ) -> tuple[str, str, int, str]:
        location = None
        if current_step > 0 and self.rng.random() < 0.6:
            prev_id = public_history["location_history"][current_step - 1][my_idx]
            prev_loc = LOCATIONS[prev_id]
            if access_mask[prev_id]:
                location = prev_loc

        if location is None:
            location = self.choose_fallback_location(context, access_mask)
        if _event_id(public_history) == "festival" and access_mask[LOCATIONS.index("social")] and self.rng.random() < 0.5:
            location = "social"

        learner_signal = _last_signal(public_history, 0)
        strategy = "cooperate"
        if current_step > 0:
            recent_defectors = self.recent_defectors(public_history, my_idx, current_step)
            chosen_loc_id = LOCATIONS.index(location)
            last_seen_locations = public_history["location_history"][current_step - 1]
            if any(last_seen_locations[agent_idx] == chosen_loc_id for agent_idx in recent_defectors):
                strategy = "defect"
        if _trust(public_history, 0) < -0.35 and self.rng.random() < 0.4:
            strategy = "defect"
        # A "back-off" signal triggers a defensive defect; a credible "help"
        # signal (the learner has been cooperating) softens punishment.
        if learner_signal == "back-off":
            strategy = "defect"
        elif learner_signal == "help" and _trust(public_history, 0) >= 0.0:
            strategy = "cooperate"

        offer = 0
        if self.token_balance > 0:
            if current_step == 0:
                offer = min(1, self.token_balance)
            else:
                trust_bonus = 1 if _trust(public_history, 0) > 0.3 else 0
                offer = min(self._last_received_offer + trust_bonus, self.token_balance)

        # Reciprocate the learner's signal: mirror back what we just heard,
        # except "back-off" which we don't broadcast (we prefer silent defection).
        if learner_signal in {"help", "trade"}:
            my_signal = learner_signal
        else:
            my_signal = "none"
        return location, strategy, offer, my_signal


class Chameleon(ScriptedOpponent):
    """Adversarial opponent that mimics the learner to corrupt weight inference.

    Mirrors the learner's previous (location, strategy, signal) with noise.
    Designed to be the hardest opponent for any policy that tries to read
    opponent intent off observed behavior, because here observed behavior IS
    the learner's own behavior reflected back.
    """

    def __init__(self, rng: np.random.Generator) -> None:
        super().__init__(weights=np.array([0.34, 0.33, 0.33], dtype=np.float32), profile="chameleon", rng=rng)

    def act(
        self,
        public_history: dict[str, Any],
        my_idx: int,
        current_step: int,
        context: int,
        access_mask: list[bool],
    ) -> tuple[str, str, int, str]:
        learner_signal = _last_signal(public_history, 0)
        strategies = public_history.get("strategy_history") or []

        # Default fallback if there's no prior step to mirror.
        if current_step == 0 or not strategies:
            location = self.choose_fallback_location(context, access_mask)
            strategy = "cooperate"
            offer = 0
            my_signal = "none"
            return location, strategy, offer, my_signal

        prev_loc_id = public_history["location_history"][current_step - 1][0]
        prev_loc = LOCATIONS[prev_loc_id]
        if not access_mask[prev_loc_id] or self.rng.random() < 0.25:
            location = self.choose_fallback_location(context, access_mask)
        else:
            location = prev_loc

        # Mirror learner strategy with 20% inversion noise (so it is not a
        # perfect tell). If we cannot observe (-1, learner not co-located with
        # us) fall back to defect-preference, since that's the worst surprise.
        prev_strat = strategies[current_step - 1][0] if strategies[current_step - 1] else 0
        if prev_strat == -1:
            strategy = "defect" if self.rng.random() < 0.6 else "cooperate"
        else:
            base = "cooperate" if prev_strat == 0 else "defect"
            flip = self.rng.random() < 0.2
            if flip:
                strategy = "defect" if base == "cooperate" else "cooperate"
            else:
                strategy = base
        # When the learner explicitly signaled "back-off", flip the mirror
        # to defect to punish bluffing/preemptive distancing.
        if learner_signal == "back-off":
            strategy = "defect"

        # Match the learner's offer roughly (one less, floor 0) so token flows
        # look reciprocal and the learner can't infer intent from offers.
        offers = public_history.get("offer_history") or []
        prev_offer = 0
        if offers and offers[current_step - 1]:
            raw = offers[current_step - 1][0]
            if isinstance(raw, int) and raw >= 0:
                prev_offer = raw
        offer = min(max(0, prev_offer - 1), self.token_balance)

        # Mirror the learner's signal verbatim; this is what makes Chameleon
        # corrupt cheap-talk based inference.
        my_signal = learner_signal
        return location, strategy, offer, my_signal


def build_opponents(profile_pool: str, rng: np.random.Generator) -> list[ScriptedOpponent]:
    if profile_pool == "easy":
        return [GreedyMoney(rng), GreedyMoney(rng)]
    if profile_pool == "mixed":
        return [GreedyMoney(rng), TitForTat(rng)]
    if profile_pool == "hard":
        partner_idx = int(rng.choice([0, 2]))
        return [Coordinator(rng, partner_idx=partner_idx), TitForTat(rng)]
    if profile_pool == "chameleon":
        return [Chameleon(rng), GreedyMoney(rng)]
    if profile_pool == "deceptive":
        partner_idx = int(rng.choice([0, 2]))
        return [Chameleon(rng), Coordinator(rng, partner_idx=partner_idx)]
    raise ValueError(
        f"Unknown profile_pool: {profile_pool!r}. "
        "Expected one of: easy, mixed, hard, chameleon, deceptive."
    )
