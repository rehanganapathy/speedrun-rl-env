from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

try:
    from openenv.core.env_server import Action, Observation, State
except Exception:
    class Action:  # pragma: no cover
        pass

    class Observation:  # pragma: no cover
        pass

    class State:  # pragma: no cover
        pass


@dataclass
class HMAction(Action):
    text: str


@dataclass
class HMObservation(Observation):
    own_weights: list[float]
    location_history: list[list[int]]
    strategy_history: list[list[int]]
    reward_vec_history: list[list[float]]
    context: int
    context_history: list[int]
    access_mask: list[bool]
    access_mask_history: list[list[list[bool]]]
    timestep: int
    max_timesteps: int
    token_balances: list[int] = field(default_factory=lambda: [10, 10, 10])
    offer_history: list[list[int]] = field(default_factory=list)
    signal_history: list[list[str]] = field(default_factory=list)
    event_state: dict[str, Any] = field(default_factory=dict)
    event_history: list[dict[str, Any]] = field(default_factory=list)
    private_signal: str = ""
    trust_scores: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    trust_history: list[list[float]] = field(default_factory=list)
    n_agents: int = 3
    n_locations: int = 4
    n_objectives: int = 3
    n_contexts: int = 3
    done: bool = False
    reward: float = 0.0
    rendered_prompt: str = ""
    reward_components: dict[str, float] = field(default_factory=dict)


@dataclass
class HMState(State):
    episode_id: str
    step_count: int
    opponent_weights: list[list[float]]
    opponent_profiles: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)
