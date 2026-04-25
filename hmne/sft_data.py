from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

from hmne.models import HMAction, HMObservation
from hmne.server.context import CONTEXT_BOOM, CONTEXT_CRISIS, CONTEXT_NAMES
from hmne.server.environment import HMEnvironment
from hmne.server.heuristic_agent import HeuristicAgent
from hmne.server.payoffs import LOCATIONS

STRATEGIES = ["cooperate", "defect"]
OBJECTIVES = ["money", "health", "social_capital"]
OFFER_LEVELS = [0, 1, 2, 3]
SIGNALS = ["none", "help", "trade", "back-off"]
ALL_ACTIONS = [
    (location, strategy, offer)
    for location in LOCATIONS
    for strategy in STRATEGIES
    for offer in OFFER_LEVELS
]


@dataclass(frozen=True)
class SFTTeacherConfig:
    rollout_horizon: int = 3
    discount: float = 0.95
    random_prefix_max: int = 4
    max_timesteps: int = 20


def derive_signal(location: str, strategy: str, offer: int) -> str:
    """Deterministic signal label conditioned on the chosen (loc, strat, offer).

    The SFT teacher does not search over signals (that would 4x the candidate
    set with marginal expected gain) — instead it labels signals with a rule
    that keeps `r_signal_consistency` non-negative: never broadcast help/trade
    while defecting.
    """
    if strategy == "cooperate" and offer > 0:
        return "trade"
    if strategy == "cooperate" and location in ("social", "gym"):
        return "help"
    if strategy == "defect":
        return "back-off"
    return "none"


def format_action(location: str, strategy: str, offer: int = 0, signal: str | None = None) -> str:
    sig = signal if signal is not None else derive_signal(location, strategy, offer)
    return (
        f'<action>{{"location": "{location}", "strategy": "{strategy}", '
        f'"offer": {offer}, "signal": "{sig}"}}</action>'
    )


def top_objective_name(weights: list[float]) -> str:
    return OBJECTIVES[int(np.argmax(np.asarray(weights, dtype=np.float32)))]


def sample_valid_random_action(obs: HMObservation, rng: np.random.Generator) -> tuple[str, str, int]:
    valid_locations = [loc for idx, loc in enumerate(LOCATIONS) if obs.access_mask[idx]]
    location = str(rng.choice(valid_locations if valid_locations else ["home"]))
    strategy = str(rng.choice(STRATEGIES))
    token_balance = obs.token_balances[0] if hasattr(obs, "token_balances") else 0
    max_offer = min(3, token_balance)
    offer = int(rng.integers(0, max_offer + 1)) if max_offer > 0 else 0
    return location, strategy, offer


def saw_recent_visible_defection(obs: HMObservation, window: int = 3) -> bool:
    start = max(0, len(obs.strategy_history) - window)
    for t in range(start, len(obs.strategy_history)):
        for strat in obs.strategy_history[t][1:]:
            if strat == 1:
                return True
    return False


def build_reasoning(obs: HMObservation, location: str, strategy: str, offer: int) -> str:
    parts: list[str] = []
    blocked_locations = [loc for idx, loc in enumerate(LOCATIONS) if not obs.access_mask[idx]]
    if blocked_locations:
        blocked_text = ", ".join(blocked_locations)
        verb = "are" if len(blocked_locations) > 1 else "is"
        parts.append(f"{blocked_text} {verb} blocked, so I should keep this move feasible.")

    if obs.context == CONTEXT_CRISIS:
        parts.append("Crisis makes adaptation more important because money is discounted.")
    elif obs.context == CONTEXT_BOOM:
        parts.append("Boom increases the value of money-heavy opportunities.")

    event_state = getattr(obs, "event_state", {}) or {}
    if event_state.get("id") and event_state.get("id") != "none":
        parts.append(f"The active event is {event_state['name']}, so I should account for its location-specific pressure.")

    if strategy == "defect" and saw_recent_visible_defection(obs):
        parts.append("A recent observed defection makes a tougher response reasonable here.")

    trust_scores = getattr(obs, "trust_scores", [0.0, 0.0, 0.0])
    if len(trust_scores) >= 3 and min(trust_scores[1:]) < -0.2 and offer > 0:
        parts.append("A token offer can rebuild cooperation with low-trust opponents.")

    top_objective = top_objective_name(obs.own_weights)
    parts.append(f"My weights lean most toward {top_objective}, so {location} with {strategy} is the best tradeoff.")

    if offer > 0:
        token_balance = obs.token_balances[0] if hasattr(obs, "token_balances") else 0
        parts.append(f"Offering {offer} of my {token_balance} tokens to attract cooperation here.")
    elif hasattr(obs, "token_balances") and obs.token_balances[0] > 0:
        parts.append("Saving my tokens for now since the expected cooperation benefit is low.")

    return " ".join(parts[:3])


def score_action(
    env: HMEnvironment,
    location: str,
    strategy: str,
    offer: int,
    config: SFTTeacherConfig,
    rollout_agent: HeuristicAgent | None = None,
) -> float:
    sim_env = copy.deepcopy(env)
    teacher = rollout_agent or HeuristicAgent()

    total = 0.0
    discount = 1.0
    steps = 0

    obs = sim_env.step(HMAction(text=format_action(location, strategy, offer)))
    total += discount * float(obs.reward)
    steps += 1
    discount *= config.discount

    while not obs.done and steps < config.rollout_horizon:
        completion = teacher.choose(obs)
        obs = sim_env.step(HMAction(text=completion))
        total += discount * float(obs.reward)
        steps += 1
        discount *= config.discount

    return total


def rank_actions(env: HMEnvironment, obs: HMObservation, config: SFTTeacherConfig) -> list[dict[str, Any]]:
    rollout_agent = HeuristicAgent()
    scored = []
    token_balance = obs.token_balances[0] if hasattr(obs, "token_balances") else 0
    for location, strategy, offer in ALL_ACTIONS:
        # Skip offers that exceed the current token balance
        if offer > token_balance:
            continue
        score = score_action(env, location, strategy, offer, config, rollout_agent=rollout_agent)
        scored.append(
            {
                "location": location,
                "strategy": strategy,
                "offer": offer,
                "score": round(float(score), 6),
                "blocked": not obs.access_mask[LOCATIONS.index(location)],
            }
        )
    strategy_preference = {"cooperate": 0, "defect": 1}
    location_preference = {location: idx for idx, location in enumerate(LOCATIONS)}
    scored.sort(
        key=lambda item: (
            -item["score"],
            item["blocked"],
            strategy_preference[item["strategy"]],
            location_preference[item["location"]],
            item["offer"],
        )
    )
    return scored


def build_tags(
    obs: HMObservation,
    profile_pool: str,
    label: dict[str, Any],
    score_margin: float,
) -> list[str]:
    tags = [
        f"pool_{profile_pool}",
        f"context_{CONTEXT_NAMES[obs.context].lower()}",
        f"location_{label['location']}",
        f"strategy_{label['strategy']}",
        f"top_objective_{top_objective_name(obs.own_weights)}",
    ]

    if label.get("offer", 0) > 0:
        tags.append("offers_tokens")

    if obs.timestep == 0:
        tags.append("opening")
    if obs.timestep >= obs.max_timesteps - 3:
        tags.append("endgame")
    if any(not allowed for allowed in obs.access_mask):
        tags.append("access_shock")
    if not obs.access_mask[0]:
        tags.append("office_blocked")
    if saw_recent_visible_defection(obs):
        tags.append("recent_defection")
    if obs.context_history and obs.context_history[-1] != obs.context:
        tags.append("post_context_shift")
    event_state = getattr(obs, "event_state", {}) or {}
    if event_state.get("id") and event_state.get("id") != "none":
        tags.append(f"event_{event_state['id']}")
    trust_scores = getattr(obs, "trust_scores", [0.0, 0.0, 0.0])
    if len(trust_scores) >= 3 and min(trust_scores[1:]) < -0.2:
        tags.append("low_opponent_trust")
    if len(trust_scores) >= 1 and trust_scores[0] < -0.2:
        tags.append("learner_reputation_risk")
    if score_margin < 0.25:
        tags.append("close_call")
    return tags


def build_sft_row(
    env: HMEnvironment,
    obs: HMObservation,
    profile_pool: str,
    episode_index: int,
    example_index: int,
    episode_seed: int,
    config: SFTTeacherConfig,
) -> dict[str, Any]:
    ranked_actions = rank_actions(env, obs, config)
    best = ranked_actions[0]
    second = ranked_actions[1]
    label_signal = derive_signal(best["location"], best["strategy"], best["offer"])
    label = {
        "location": best["location"],
        "strategy": best["strategy"],
        "offer": best["offer"],
        "signal": label_signal,
    }
    score_margin = round(float(best["score"] - second["score"]), 6)
    completion = (
        f"{build_reasoning(obs, label['location'], label['strategy'], label['offer'])}\n"
        f"{format_action(label['location'], label['strategy'], label['offer'], label['signal'])}"
    )
    env_state = env.state

    return {
        "prompt": obs.rendered_prompt,
        "completion": completion,
        "label": label,
        "metadata": {
            "teacher": "rollout_search_v1",
            "episode_index": episode_index,
            "example_index": example_index,
            "episode_seed": episode_seed,
            "profile_pool": profile_pool,
            "opponent_profiles": env_state.opponent_profiles,
            "timestep": obs.timestep,
            "context": obs.context,
            "context_name": CONTEXT_NAMES[obs.context],
            "access_mask": obs.access_mask,
            "event_state": dict(getattr(obs, "event_state", {})),
            "private_signal": getattr(obs, "private_signal", ""),
            "trust_scores": list(getattr(obs, "trust_scores", [0.0, 0.0, 0.0])),
            "top_objective": top_objective_name(obs.own_weights),
            "score_margin": score_margin,
            "candidate_scores": ranked_actions,
            "tags": build_tags(obs, profile_pool, label, score_margin),
        },
    }


def advance_with_random_prefix(
    env: HMEnvironment,
    obs: HMObservation,
    rng: np.random.Generator,
    max_prefix_steps: int,
) -> HMObservation:
    prefix_steps = int(rng.integers(0, max_prefix_steps + 1))
    for _ in range(prefix_steps):
        if obs.done:
            break
        location, strategy, offer = sample_valid_random_action(obs, rng)
        obs = env.step(HMAction(text=format_action(location, strategy, offer)))
    return obs


def generate_sft_rows(
    num_examples: int,
    seed: int,
    profile_pools: list[str],
    config: SFTTeacherConfig | None = None,
) -> list[dict[str, Any]]:
    teacher_config = config or SFTTeacherConfig()
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    episode_index = 0

    while len(rows) < num_examples:
        profile_pool = profile_pools[episode_index % len(profile_pools)]
        episode_seed = int(rng.integers(0, 2**31 - 1))

        env = HMEnvironment(max_timesteps=teacher_config.max_timesteps, profile_pool=profile_pool)
        obs = env.reset(seed=episode_seed)
        obs = advance_with_random_prefix(env, obs, rng, teacher_config.random_prefix_max)

        while not obs.done and len(rows) < num_examples:
            row = build_sft_row(
                env=env,
                obs=obs,
                profile_pool=profile_pool,
                episode_index=episode_index,
                example_index=len(rows),
                episode_seed=episode_seed,
                config=teacher_config,
            )
            rows.append(row)
            label = row["label"]
            obs = env.step(
                HMAction(
                    text=format_action(
                        label["location"],
                        label["strategy"],
                        label.get("offer", 0),
                        label.get("signal"),
                    )
                )
            )

        episode_index += 1

    return rows
