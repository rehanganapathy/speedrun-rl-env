from __future__ import annotations

import json
import re

ACTION_RE = re.compile(r"<action>(.*?)</action>", re.DOTALL)
VALID_LOCATIONS = {"office", "home", "gym", "social"}
VALID_STRATEGIES = {"cooperate", "defect"}
# Cheap-talk channel. Public, broadcast next step, used by Coordinator / TitForTat /
# Chameleon to condition behavior. "none" means no signal sent this step.
VALID_SIGNALS = {"none", "help", "trade", "back-off"}
DEFAULT_ACTION = {
    "location": "home",
    "strategy": "cooperate",
    "offer": 0,
    "signal": "none",
}


def parse_action(text: str) -> tuple[dict[str, str | int], dict[str, bool]]:
    """Returns (parsed_action, reward_flags).

    The action dict contains `location`, `strategy`, `offer` (int >= 0), and
    `signal` (one of `none`/`help`/`trade`/`back-off`). reward_flags has
    `format_ok`, `validity_ok`, `offer_ok`, and `signal_ok`.

    `signal` is optional in the JSON for backward compatibility with adapters
    trained against the v1 schema; it defaults to `"none"` when missing.
    """
    matches = ACTION_RE.findall(text or "")
    if not matches:
        return DEFAULT_ACTION.copy(), {
            "format_ok": False,
            "validity_ok": False,
            "offer_ok": False,
            "signal_ok": False,
        }

    raw = matches[-1].strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return DEFAULT_ACTION.copy(), {
            "format_ok": False,
            "validity_ok": False,
            "offer_ok": False,
            "signal_ok": False,
        }

    loc = parsed.get("location")
    strat = parsed.get("strategy")
    if loc not in VALID_LOCATIONS or strat not in VALID_STRATEGIES:
        return DEFAULT_ACTION.copy(), {
            "format_ok": True,
            "validity_ok": False,
            "offer_ok": False,
            "signal_ok": False,
        }

    raw_offer = parsed.get("offer", 0)
    offer_ok = True
    try:
        offer = int(raw_offer)
        if offer < 0:
            offer = 0
            offer_ok = False
    except (TypeError, ValueError):
        offer = 0
        offer_ok = False

    raw_signal = parsed.get("signal", "none")
    signal_ok = True
    if not isinstance(raw_signal, str) or raw_signal not in VALID_SIGNALS:
        raw_signal = "none"
        signal_ok = False

    return (
        {"location": loc, "strategy": strat, "offer": offer, "signal": raw_signal},
        {
            "format_ok": True,
            "validity_ok": True,
            "offer_ok": offer_ok,
            "signal_ok": signal_ok,
        },
    )
