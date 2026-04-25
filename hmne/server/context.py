from __future__ import annotations

import numpy as np

CONTEXT_NORMAL = 0
CONTEXT_BOOM = 1
CONTEXT_CRISIS = 2

CONTEXT_NAMES = {
    CONTEXT_NORMAL: "NORMAL",
    CONTEXT_BOOM: "BOOM",
    CONTEXT_CRISIS: "CRISIS",
}

CONTEXT_MODIFIERS = {
    CONTEXT_NORMAL: np.array([1.0, 1.0, 1.0], dtype=np.float32),
    CONTEXT_BOOM: np.array([1.5, 1.0, 1.2], dtype=np.float32),
    CONTEXT_CRISIS: np.array([0.3, 1.0, 1.5], dtype=np.float32),
}

TRANSITION_MATRIX = np.array(
    [
        [0.85, 0.10, 0.05],
        [0.20, 0.75, 0.05],
        [0.15, 0.05, 0.80],
    ],
    dtype=np.float32,
)

# context -> [office, home, gym, social]
SHOCK_TABLE = {
    CONTEXT_NORMAL: np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    CONTEXT_BOOM: np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    CONTEXT_CRISIS: np.array([0.15, 0.0, 0.05, 0.0], dtype=np.float32),
}

STATIONARY = np.array([0.55, 0.25, 0.20], dtype=np.float32)


class ContextEngine:
    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def sample_initial_context(self) -> int:
        return int(self.rng.choice([0, 1, 2], p=STATIONARY))

    def next_context(self, current: int) -> int:
        return int(self.rng.choice([0, 1, 2], p=TRANSITION_MATRIX[current]))


class AccessShockEngine:
    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.persisted_masks: dict[int, np.ndarray] = {}
        self.last_context: int | None = None

    def reset(self, n_agents: int) -> None:
        self.persisted_masks = {i: np.array([True, True, True, True], dtype=bool) for i in range(n_agents)}
        self.last_context = None

    def step_masks(self, context: int, n_agents: int) -> list[list[bool]]:
        masks: list[list[bool]] = []
        context_changed = self.last_context is not None and self.last_context != context

        for agent_idx in range(n_agents):
            if context_changed and self.rng.random() >= 0.5:
                base_mask = np.array([True, True, True, True], dtype=bool)
            else:
                base_mask = self.persisted_masks.get(agent_idx, np.array([True, True, True, True], dtype=bool)).copy()

            probs = SHOCK_TABLE[context]
            newly_blocked = self.rng.random(4) < probs
            # False means blocked
            base_mask = np.logical_and(base_mask, np.logical_not(newly_blocked))
            # home and social are guaranteed open in v1
            base_mask[1] = True
            base_mask[3] = True

            self.persisted_masks[agent_idx] = base_mask.copy()
            masks.append(base_mask.tolist())

        self.last_context = context
        return masks
