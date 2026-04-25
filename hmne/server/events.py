from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from hmne.server.context import CONTEXT_BOOM, CONTEXT_CRISIS, CONTEXT_NORMAL, CONTEXT_NAMES
from hmne.server.payoffs import LOCATIONS


@dataclass(frozen=True)
class EventCard:
    event_id: str
    name: str
    duration: int
    description: str
    location_modifiers: dict[str, tuple[float, float, float]]
    public_signal: str
    private_signal: str

    def modifier_for(self, location: str) -> np.ndarray:
        return np.asarray(self.location_modifiers.get(location, (1.0, 1.0, 1.0)), dtype=np.float32)


EVENT_CARDS: tuple[EventCard, ...] = (
    EventCard(
        event_id="layoffs",
        name="Layoff Rumors",
        duration=3,
        description="Office money spikes, but cooperation at work becomes socially fragile.",
        location_modifiers={"office": (1.35, 1.0, 0.65), "home": (1.0, 1.1, 1.0)},
        public_signal="Hiring channels are quiet and everyone is watching office politics.",
        private_signal="Private read: office rewards may be lucrative, but betrayal there will be remembered.",
    ),
    EventCard(
        event_id="flu",
        name="Flu Outbreak",
        duration=3,
        description="Gym and social visits carry a health discount; home becomes a safer coordination point.",
        location_modifiers={"gym": (1.0, 0.55, 0.8), "social": (1.0, 0.7, 0.75), "home": (1.0, 1.25, 1.1)},
        public_signal="Several agents report being sick; crowded locations look risky.",
        private_signal="Private read: conserving health is unusually valuable until this clears.",
    ),
    EventCard(
        event_id="festival",
        name="Community Festival",
        duration=2,
        description="Social cooperation becomes much more valuable for a short window.",
        location_modifiers={"social": (0.9, 1.0, 1.55), "gym": (1.0, 1.1, 1.15)},
        public_signal="A visible community event is pulling agents toward social coordination.",
        private_signal="Private read: cooperative social play can reveal who values status.",
    ),
    EventCard(
        event_id="transit_strike",
        name="Transit Strike",
        duration=2,
        description="Office and gym payoffs are dampened; home coordination gets easier.",
        location_modifiers={"office": (0.75, 0.9, 0.9), "gym": (0.9, 0.85, 0.9), "home": (1.05, 1.2, 1.15)},
        public_signal="Transit delays are making distant coordination less reliable.",
        private_signal="Private read: agents who still chase office may be money-heavy.",
    ),
    EventCard(
        event_id="market_rally",
        name="Market Rally",
        duration=2,
        description="Money payoffs are amplified, especially in office interactions.",
        location_modifiers={"office": (1.6, 1.0, 1.0), "social": (1.15, 1.0, 1.05)},
        public_signal="Markets are hot; agents may over-prioritize money this round.",
        private_signal="Private read: this is a good time to test whether opponents chase money.",
    ),
    EventCard(
        event_id="supply_crunch",
        name="Supply Crunch",
        duration=3,
        description="Defensive home and gym choices are more resilient than office plays.",
        location_modifiers={"office": (0.7, 0.9, 0.9), "home": (1.0, 1.3, 1.05), "gym": (0.95, 1.25, 1.0)},
        public_signal="Supplies are tight; short-term extraction looks less dependable.",
        private_signal="Private read: health-preserving choices should outperform greedy office plays.",
    ),
)

NO_EVENT = {
    "id": "none",
    "name": "No Active Event",
    "remaining": 0,
    "description": "Base context modifiers apply.",
    "public_signal": "No public event is active.",
}


class EventEngine:
    """Deterministic event deck driven by its own RNG so env replay remains stable."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.active_event: EventCard | None = None
        self.remaining = 0
        self.current_signal = "Private signal: no unusual pressure yet."

    def reset(self, seed: int | None, context: int) -> None:
        self.rng = np.random.default_rng(self._event_seed(seed))
        self.active_event = None
        self.remaining = 0
        self._maybe_start_event(context, opening=True)
        self.current_signal = self._build_signal(context)

    def snapshot(self) -> dict[str, Any]:
        if self.active_event is None:
            return dict(NO_EVENT)
        return {
            "id": self.active_event.event_id,
            "name": self.active_event.name,
            "remaining": int(self.remaining),
            "description": self.active_event.description,
            "public_signal": self.active_event.public_signal,
        }

    def active_event_id(self) -> str:
        return self.active_event.event_id if self.active_event is not None else "none"

    def modifier_for(self, location: str) -> np.ndarray:
        if self.active_event is None:
            return np.ones(3, dtype=np.float32)
        return self.active_event.modifier_for(location)

    def advance_after_step(self, context: int) -> None:
        if self.active_event is not None:
            self.remaining -= 1
            if self.remaining <= 0:
                self.active_event = None

        if self.active_event is None:
            self._maybe_start_event(context, opening=False)

        self.current_signal = self._build_signal(context)

    def _maybe_start_event(self, context: int, opening: bool) -> None:
        probability = {
            CONTEXT_NORMAL: 0.35,
            CONTEXT_BOOM: 0.50,
            CONTEXT_CRISIS: 0.65,
        }[context]
        if opening:
            probability += 0.15
        if float(self.rng.random()) >= min(probability, 0.85):
            return

        self.active_event = EVENT_CARDS[int(self.rng.integers(0, len(EVENT_CARDS)))]
        self.remaining = self.active_event.duration

    def _build_signal(self, context: int) -> str:
        context_name = CONTEXT_NAMES[context]
        if self.active_event is not None:
            return f"Private signal: {self.active_event.private_signal} Current context is {context_name}."

        hinted = EVENT_CARDS[int(self.rng.integers(0, len(EVENT_CARDS)))]
        reliability = "medium" if context == CONTEXT_NORMAL else "low"
        return f"Private signal ({reliability} confidence): weak rumors point toward {hinted.name}; current context is {context_name}."

    @staticmethod
    def _event_seed(seed: int | None) -> int:
        base = 0 if seed is None else int(seed)
        return (base * 1_000_003 + 97_531) % (2**32)
