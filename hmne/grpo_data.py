from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from hmne.models import HMAction
from hmne.server.action_parser import parse_action
from hmne.server.context import CONTEXT_NAMES
from hmne.server.environment import HMEnvironment
from hmne.server.heuristic_agent import HeuristicAgent
from hmne.server.payoffs import LOCATIONS
from hmne.sft_data import STRATEGIES, format_action, sample_valid_random_action


@dataclass(frozen=True)
class PromptDatasetConfig:
    max_timesteps: int = 20
    random_prefix_max: int = 4
    exploration_rate: float = 0.35


def choose_behavior_action(obs, rng: np.random.Generator, heuristic_agent: HeuristicAgent, exploration_rate: float) -> str:
    if float(rng.random()) < exploration_rate:
        location, strategy, offer = sample_valid_random_action(obs, rng)
        return format_action(location, strategy, offer)
    return heuristic_agent.choose(obs)


def replay_prompt_state(
    profile_pool: str,
    episode_seed: int,
    prefix_actions: list[str],
    max_timesteps: int = 20,
) -> tuple[HMEnvironment, Any]:
    env = HMEnvironment(max_timesteps=max_timesteps, profile_pool=profile_pool)
    obs = env.reset(seed=episode_seed)
    for action_text in prefix_actions:
        obs = env.step(HMAction(text=action_text))
    return env, obs


def evaluate_completion(
    prompt: str,
    completion: str,
    profile_pool: str,
    episode_seed: int,
    prefix_actions: list[str],
    max_timesteps: int = 20,
    verify_prompt: bool = True,
) -> dict[str, Any]:
    env, obs = replay_prompt_state(
        profile_pool=profile_pool,
        episode_seed=episode_seed,
        prefix_actions=prefix_actions,
        max_timesteps=max_timesteps,
    )

    if verify_prompt and obs.rendered_prompt != prompt:
        raise ValueError("Prompt replay mismatch while evaluating GRPO completion.")

    next_obs = env.step(HMAction(text=completion))
    parsed, flags = parse_action(completion)
    return {
        "reward": float(next_obs.reward),
        "reward_components": {key: float(value) for key, value in next_obs.reward_components.items()},
        "parsed_action": parsed,
        "format_ok": bool(flags["format_ok"]),
        "validity_ok": bool(flags["validity_ok"]),
        "signal_ok": bool(flags.get("signal_ok", True)),
        "next_context": int(next_obs.context),
        "next_access_mask": list(next_obs.access_mask),
        "event_state": dict(next_obs.event_history[-1]) if next_obs.event_history else dict(next_obs.event_state),
        "next_event_state": dict(next_obs.event_state),
        "trust_scores": list(next_obs.trust_scores),
    }


def generate_prompt_rows(
    num_examples: int,
    seed: int,
    profile_pool: str,
    config: PromptDatasetConfig | None = None,
) -> list[dict[str, Any]]:
    prompt_config = config or PromptDatasetConfig()
    rng = np.random.default_rng(seed)
    heuristic_agent = HeuristicAgent()
    rows: list[dict[str, Any]] = []
    episode_index = 0

    while len(rows) < num_examples:
        episode_seed = int(rng.integers(0, 2**31 - 1))
        env = HMEnvironment(max_timesteps=prompt_config.max_timesteps, profile_pool=profile_pool)
        obs = env.reset(seed=episode_seed)
        prefix_actions: list[str] = []

        prefix_steps = int(rng.integers(0, prompt_config.random_prefix_max + 1))
        for _ in range(prefix_steps):
            if obs.done:
                break
            action_text = choose_behavior_action(obs, rng, heuristic_agent, prompt_config.exploration_rate)
            prefix_actions.append(action_text)
            obs = env.step(HMAction(text=action_text))

        while not obs.done and len(rows) < num_examples:
            rows.append(
                {
                    "prompt": obs.rendered_prompt,
                    "profile_pool": profile_pool,
                    "episode_seed": episode_seed,
                    "prefix_actions": prefix_actions[:],
                    "prefix_length": len(prefix_actions),
                    "episode_index": episode_index,
                    "timestep": obs.timestep,
                    "context": obs.context,
                    "context_name": CONTEXT_NAMES[obs.context],
                    "access_mask": obs.access_mask[:],
                    "event_state": dict(obs.event_state),
                    "trust_scores": obs.trust_scores[:],
                }
            )

            action_text = choose_behavior_action(obs, rng, heuristic_agent, prompt_config.exploration_rate)
            prefix_actions.append(action_text)
            obs = env.step(HMAction(text=action_text))

        episode_index += 1

    return rows


def summarize_reward_batch(results: list[dict[str, Any]]) -> dict[str, float]:
    if not results:
        return {}

    n = float(len(results))
    component_totals: dict[str, float] = {}
    location_counts = {location: 0.0 for location in LOCATIONS}
    strategy_counts = {strategy: 0.0 for strategy in STRATEGIES}
    signal_counts = {signal: 0.0 for signal in ("none", "help", "trade", "back-off")}
    format_failures = 0.0
    validity_failures = 0.0
    signal_failures = 0.0
    total_offers = 0.0
    nonzero_offers = 0.0
    active_events = 0.0
    event_counts: dict[str, float] = {}
    trust_totals = [0.0, 0.0, 0.0]

    for result in results:
        for key, value in result["reward_components"].items():
            component_totals[key] = component_totals.get(key, 0.0) + float(value)

        if not result["format_ok"]:
            format_failures += 1.0
        if not result["validity_ok"]:
            validity_failures += 1.0
        if not result.get("signal_ok", True):
            signal_failures += 1.0

        if result["validity_ok"]:
            location_counts[result["parsed_action"]["location"]] += 1.0
            strategy_counts[result["parsed_action"]["strategy"]] += 1.0
            offer_val = result["parsed_action"].get("offer", 0)
            total_offers += float(offer_val)
            if offer_val > 0:
                nonzero_offers += 1.0
            signal_val = str(result["parsed_action"].get("signal", "none"))
            if signal_val in signal_counts:
                signal_counts[signal_val] += 1.0

        event_state = result.get("event_state") or {}
        event_id = str(event_state.get("id", "none"))
        event_counts[event_id] = event_counts.get(event_id, 0.0) + 1.0
        if event_id != "none":
            active_events += 1.0

        trust_scores = result.get("trust_scores") or [0.0, 0.0, 0.0]
        for idx in range(min(3, len(trust_scores))):
            trust_totals[idx] += float(trust_scores[idx])

    metrics = {f"hmne/{key}": value / n for key, value in component_totals.items()}
    metrics["hmne/format_failure_rate"] = format_failures / n
    metrics["hmne/validity_failure_rate"] = validity_failures / n
    metrics["hmne/signal_failure_rate"] = signal_failures / n
    metrics["hmne/mean_offer"] = total_offers / n
    metrics["hmne/nonzero_offer_rate"] = nonzero_offers / n
    metrics["hmne/active_event_rate"] = active_events / n
    for idx, value in enumerate(trust_totals):
        metrics[f"hmne/mean_trust_agent{idx}"] = value / n
    for location, count in location_counts.items():
        metrics[f"hmne/location_rate/{location}"] = count / n
    for strategy, count in strategy_counts.items():
        metrics[f"hmne/strategy_rate/{strategy}"] = count / n
    for signal_name, count in signal_counts.items():
        metrics[f"hmne/signal_rate/{signal_name}"] = count / n
    for event_id, count in event_counts.items():
        metrics[f"hmne/event_rate/{event_id}"] = count / n
    return metrics
