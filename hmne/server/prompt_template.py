from __future__ import annotations

from collections import Counter

from hmne.server.context import CONTEXT_NAMES
from hmne.server.payoffs import LOCATIONS

CONTEXT_DESCRIPTIONS = {
    0: "NORMAL (base payoffs apply)",
    1: "BOOM (money payoffs boosted 50%, social_capital boosted 20%)",
    2: "CRISIS (money payoffs reduced to 30%, social_capital boosted 50%)",
}


def _format_access(mask: list[bool]) -> str:
    pairs = []
    for i, loc in enumerate(LOCATIONS):
        pairs.append(f"{loc}={'ok' if mask[i] else 'BLOCKED'}")
    return ", ".join(pairs)


def _format_agent_action(
    locs: list[int],
    strats: list[int],
    offers: list[int],
    signals: list[str] | None,
    agent_idx: int,
) -> str:
    loc = LOCATIONS[locs[agent_idx]]
    if strats[agent_idx] == -1:
        s = "?"
        o = "?"
    else:
        s = "coop" if strats[agent_idx] == 0 else "defect"
        o = str(offers[agent_idx]) if offers[agent_idx] >= 0 else "?"
    sig = "none"
    if signals is not None and agent_idx < len(signals):
        sig = signals[agent_idx] or "none"
    return f"{loc}/{s}(offer={o},signal={sig})"


def _format_event(event_state: dict) -> str:
    if not event_state or event_state.get("id") == "none":
        return "No active event. Base context modifiers apply."
    return (
        f"{event_state['name']} ({event_state['remaining']} steps left): "
        f"{event_state['description']} Public signal: {event_state['public_signal']}"
    )


def _format_trust(obs) -> str:
    scores = getattr(obs, "trust_scores", [0.0, 0.0, 0.0])
    line = f"  you: {scores[0]:+.2f}  agent1: {scores[1]:+.2f}  agent2: {scores[2]:+.2f}"
    if getattr(obs, "trust_history", None):
        prev = obs.trust_history[-2] if len(obs.trust_history) > 1 else [0.0, 0.0, 0.0]
        delta = [scores[i] - prev[i] for i in range(3)]
        line += f"  recent change: you {delta[0]:+.2f}, agent1 {delta[1]:+.2f}, agent2 {delta[2]:+.2f}"
    return line


def _opponent_summary(obs) -> str:
    lines = []
    for opp in [1, 2]:
        visits = Counter()
        coop = 0
        defect = 0
        seen = 0
        total_offers_seen = 0
        offer_count = 0
        signal_counts: Counter = Counter()
        for t in range(len(obs.location_history)):
            loc_id = obs.location_history[t][opp]
            visits[LOCATIONS[loc_id]] += 1
            strat = obs.strategy_history[t][opp]
            if strat != -1:
                seen += 1
                if strat == 0:
                    coop += 1
                else:
                    defect += 1
                if t < len(obs.offer_history) and obs.offer_history[t][opp] >= 0:
                    total_offers_seen += obs.offer_history[t][opp]
                    offer_count += 1
            sig_history = getattr(obs, "signal_history", None)
            if sig_history and t < len(sig_history) and opp < len(sig_history[t]):
                sig = sig_history[t][opp] or "none"
                if sig != "none":
                    signal_counts[sig] += 1

        line = (
            f"  agent{opp}: {visits['office']} visits to office, {visits['social']} social, "
            f"{visits['home']} home, {visits['gym']} gym; cooperated {coop}/{seen} when observed"
        )
        if seen > 0 and defect > 0:
            line = line.replace("cooperated", f"defected {defect}/{seen}; cooperated")
        if offer_count > 0:
            line += f"; offered {total_offers_seen} tokens across {offer_count} observed steps"
        if signal_counts:
            sig_text = ", ".join(f"{k}x{v}" for k, v in signal_counts.most_common())
            line += f"; broadcast signals {sig_text}"
        if hasattr(obs, "trust_scores"):
            line += f"; trust {obs.trust_scores[opp]:+.2f}"
        lines.append(line)
    return "\n".join(lines)


def render_observation(obs) -> str:
    w = obs.own_weights
    lines: list[str] = []
    lines.append("You are Agent 0 in a 3-agent strategic environment with hidden preferences.")
    lines.append("")
    lines.append("YOUR PRIVATE WEIGHTS (only you can see these):")
    lines.append(f"  money: {w[0]:.2f}  health: {w[1]:.2f}  social_capital: {w[2]:.2f}")
    lines.append("")
    lines.append("CURRENT WORLD STATE:")
    lines.append(f"  Step: {obs.timestep} / {obs.max_timesteps}")
    lines.append(f"  Context: {CONTEXT_DESCRIPTIONS[obs.context]}")
    lines.append(f"  Your access this step: {_format_access(obs.access_mask)}")
    lines.append("")
    lines.append("ACTIVE EVENT LAYER:")
    lines.append(f"  {_format_event(getattr(obs, 'event_state', {}))}")
    lines.append(f"  {getattr(obs, 'private_signal', 'Private signal: unavailable.')}")
    lines.append("")
    lines.append("TOKEN BALANCES:")
    lines.append(f"  you: {obs.token_balances[0]}  agent1: {obs.token_balances[1]}  agent2: {obs.token_balances[2]}")
    lines.append("  (Tokens are tradeable. Attach an offer to incentivize cooperation. Remaining tokens convert to utility at episode end.)")
    lines.append("")
    lines.append("TRUST / REPUTATION:")
    lines.append(_format_trust(obs))
    lines.append("  (Cooperation and useful offers raise trust; opportunistic defection lowers it and changes opponent behavior.)")
    lines.append("")
    lines.append("PUBLIC SIGNALS LAYER:")
    lines.append('  You can broadcast a one-word "signal" each step: "help" (request cooperation),')
    lines.append('  "trade" (offer a deal), "back-off" (warn) or "none". Signals are public and influence')
    lines.append("  opponent reactions. Sending help/trade then defecting incurs a small consistency penalty.")
    lines.append("")
    lines.append("RECENT HISTORY (last 3 steps shown):")

    start = max(0, len(obs.location_history) - 3)
    if len(obs.location_history) == 0:
        lines.append("  (no prior steps)")
    sig_history = getattr(obs, "signal_history", None)
    for t in range(start, len(obs.location_history)):
        locs = obs.location_history[t]
        strats = obs.strategy_history[t]
        offers = obs.offer_history[t] if t < len(obs.offer_history) else [-1, -1, -1]
        signals_row = sig_history[t] if sig_history and t < len(sig_history) else None

        r = obs.reward_vec_history[t]
        util = obs.reward_components_history[t]["r_utility"] if hasattr(obs, "reward_components_history") else 0.0
        lines.append(
            f"  Step {t + 1} | {CONTEXT_NAMES[obs.context_history[t]]} | "
            f"you: {_format_agent_action(locs, strats, offers, signals_row, 0)}  "
            f"agent1: {_format_agent_action(locs, strats, offers, signals_row, 1)}  "
            f"agent2: {_format_agent_action(locs, strats, offers, signals_row, 2)}"
        )
        if hasattr(obs, "event_history") and t < len(obs.event_history):
            event = obs.event_history[t]
            if event.get("id") != "none":
                lines.append(f"          event: {event['name']} ({event['remaining']} steps left)")
        lines.append(
            f"          your reward vec: [{r[0]:+0.0f}, {r[1]:+0.0f}, {r[2]:+0.0f}]  utility: {util:+0.2f}"
        )

    lines.append("")
    lines.append("OBSERVED OPPONENT BEHAVIOR (cumulative):")
    lines.append(_opponent_summary(obs))
    lines.append("")
    lines.append("Choose your action for this step. You must output exactly one <action> block.")
    lines.append('Format: <action>{"location": "...", "strategy": "...", "offer": N, "signal": "..."}</action>')
    lines.append("where offer is the number of tokens (0 to your balance) to pay co-located cooperators")
    lines.append('and signal is one of "none" / "help" / "trade" / "back-off".')
    return "\n".join(lines)
