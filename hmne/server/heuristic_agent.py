from __future__ import annotations

import numpy as np

from hmne.server.context import CONTEXT_MODIFIERS
from hmne.server.events import EVENT_CARDS
from hmne.server.payoffs import LOCATIONS, SOLO_REWARDS

EVENT_BY_ID = {event.event_id: event for event in EVENT_CARDS}


class HeuristicAgent:
    def choose(self, obs) -> str:
        weights = np.array(obs.own_weights, dtype=np.float32)
        mod = CONTEXT_MODIFIERS[obs.context]
        event_state = getattr(obs, "event_state", {}) or {}
        event = EVENT_BY_ID.get(event_state.get("id"))

        best_loc = "home"
        best_val = -1e9
        for i, loc in enumerate(LOCATIONS):
            if not obs.access_mask[i]:
                continue
            event_mod = event.modifier_for(loc) if event is not None else np.ones(3, dtype=np.float32)
            v = float(np.dot(weights, SOLO_REWARDS[loc] * mod * event_mod))
            if v > best_val:
                best_val = v
                best_loc = loc

        strategy = "cooperate"
        if obs.timestep > 0 and len(obs.location_history) > 0:
            last = obs.location_history[-1]
            if last[0] == last[1] and obs.strategy_history[-1][1] == 1:
                strategy = "defect"
        if getattr(obs, "trust_scores", [0.0, 0.0, 0.0])[0] < -0.4:
            strategy = "cooperate"

        offer = 0
        token_balance = obs.token_balances[0] if hasattr(obs, "token_balances") else 0
        if token_balance > 0 and strategy == "cooperate":
            trust_scores = getattr(obs, "trust_scores", [0.0, 0.0, 0.0])
            low_opponent_trust = min(trust_scores[1:]) < -0.2 if len(trust_scores) >= 3 else False
            if best_loc in ("social", "gym"):
                offer = min(3 if event_state.get("id") == "festival" else 2, token_balance)
            elif best_loc == "home":
                offer = min(1, token_balance)
            if low_opponent_trust:
                offer = max(0, offer - 1)

        # Signal heuristic: when we plan to cooperate AND we're putting tokens
        # on the table, broadcast "trade" (consistency-preserving). When we
        # plan to defect under suspicion, broadcast "back-off" to anchor a
        # defensive narrative. Otherwise stay silent so opponents can't read us.
        if strategy == "cooperate" and offer > 0:
            signal = "trade"
        elif strategy == "cooperate" and best_loc in ("social", "gym"):
            signal = "help"
        elif strategy == "defect":
            signal = "back-off"
        else:
            signal = "none"

        return (
            "I will choose a feasible location with strong utility under the current layered state.\n"
            f'<action>{{"location": "{best_loc}", "strategy": "{strategy}", "offer": {offer}, "signal": "{signal}"}}</action>'
        )
