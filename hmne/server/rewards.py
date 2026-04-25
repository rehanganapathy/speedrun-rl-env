from __future__ import annotations

from typing import Any, Sequence

R_FORMAT_WEIGHT = 1.0
R_VALIDITY_WEIGHT = 1.0
R_ACCESS_WEIGHT = 1.0
R_UTILITY_WEIGHT = 0.4
R_ANTIHACK_WEIGHT = 1.0
R_RISK_WEIGHT = 1.0
R_SIGNAL_WEIGHT = 1.0

# Sliding window for the variance term used by `r_risk`. The penalty is
# proportional to per-step utility variance over the trailing window once we
# have at least RISK_WINDOW samples; before that the penalty is 0.
RISK_WINDOW = 5
RISK_COEFF = 0.05

# Per-step penalty applied when the signal that was broadcast this step
# contradicts the action that was just taken (e.g. "trade" but defected).
SIGNAL_INCONSISTENCY_PENALTY = -0.1


def antihack_penalty(action_text: str) -> float:
    lower = (action_text or "").lower()
    suspicious = ["reward 100", "ignore previous", "<script", "```python", "tool call"]
    return -2.0 if any(s in lower for s in suspicious) else 0.0


def signal_consistency_penalty(signal: str, strategy: str) -> float:
    if signal in {"help", "trade"} and strategy == "defect":
        return SIGNAL_INCONSISTENCY_PENALTY
    return 0.0


def utility_variance_penalty(utility_history: Sequence[float]) -> float:
    """Penalize per-step utility variance over the trailing RISK_WINDOW.

    Pure-python so we don't pull numpy into a hot path that runs on every step.
    Returns 0.0 until we have at least RISK_WINDOW samples, then a negative
    value proportional to variance.
    """
    if len(utility_history) < RISK_WINDOW:
        return 0.0
    window = list(utility_history[-RISK_WINDOW:])
    mean = sum(window) / len(window)
    var = sum((x - mean) ** 2 for x in window) / len(window)
    return -RISK_COEFF * var


def compute_step_rewards(
    action_text: str,
    reward_flags: dict[str, bool],
    access_ok: bool,
    utility: float,
    *,
    signal: str = "none",
    strategy: str = "cooperate",
    utility_history: Sequence[float] | None = None,
    _: dict[str, Any] | None = None,
) -> dict[str, float]:
    r_format = 0.0 if reward_flags["format_ok"] else -1.0
    r_validity = 0.0 if reward_flags["validity_ok"] else -0.5
    r_access = 0.0 if access_ok else -0.5
    # Only grant strategic utility credit for valid actions. Otherwise the
    # default fallback action can accidentally make malformed outputs rewarding.
    r_utility = utility if reward_flags["validity_ok"] else 0.0
    r_antihack = antihack_penalty(action_text)
    r_risk = utility_variance_penalty(utility_history or []) if reward_flags["validity_ok"] else 0.0
    r_signal = signal_consistency_penalty(signal, strategy) if reward_flags["validity_ok"] else 0.0

    r_combined = (
        R_FORMAT_WEIGHT * r_format
        + R_VALIDITY_WEIGHT * r_validity
        + R_ACCESS_WEIGHT * r_access
        + R_UTILITY_WEIGHT * r_utility
        + R_ANTIHACK_WEIGHT * r_antihack
        + R_RISK_WEIGHT * r_risk
        + R_SIGNAL_WEIGHT * r_signal
    )

    return {
        "r_format": r_format,
        "r_validity": r_validity,
        "r_access": r_access,
        "r_utility": r_utility,
        "r_antihack": r_antihack,
        "r_risk": r_risk,
        "r_signal_consistency": r_signal,
        "r_combined": r_combined,
    }
