from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any, Iterable

CASINO_PRIORITY_LEVELS = ["High", "Medium", "Low"]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(rows: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def prompt_completion_to_text(prompt: str, completion: str) -> str:
    return prompt.rstrip() + "\n" + completion.lstrip()


def rows_to_autotrain_text(rows: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    formatted: list[dict[str, str]] = []
    for row in rows:
        if "text" in row:
            text = str(row["text"]).strip()
        else:
            text = prompt_completion_to_text(str(row["prompt"]), str(row["completion"]))
        formatted.append({"text": text})
    return formatted


def split_rows(
    rows: list[dict[str, Any]],
    train_ratio: float = 0.9,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not rows:
        return [], []

    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)

    if len(shuffled) == 1:
        return shuffled, []

    train_count = int(round(len(shuffled) * train_ratio))
    train_count = max(1, min(train_count, len(shuffled) - 1))
    return shuffled[:train_count], shuffled[train_count:]


def blend_auxiliary_rows(
    primary_rows: list[dict[str, Any]],
    auxiliary_rows: list[dict[str, Any]],
    auxiliary_fraction: float,
    seed: int = 42,
) -> list[dict[str, Any]]:
    if not primary_rows or not auxiliary_rows or auxiliary_fraction <= 0.0:
        return list(primary_rows)

    if auxiliary_fraction >= 1.0:
        return list(auxiliary_rows)

    rng = random.Random(seed)
    target_auxiliary = int(round(len(primary_rows) * auxiliary_fraction / (1.0 - auxiliary_fraction)))
    if target_auxiliary <= 0:
        return list(primary_rows)

    shuffled_auxiliary = list(auxiliary_rows)
    rng.shuffle(shuffled_auxiliary)
    selected = shuffled_auxiliary[: min(target_auxiliary, len(auxiliary_rows))]
    blended = list(primary_rows) + selected
    rng.shuffle(blended)
    return blended


def priority_order_from_participant(participant_info: dict[str, Any]) -> list[str]:
    value_map = participant_info.get("value2issue", {})
    return [str(value_map[level]) for level in CASINO_PRIORITY_LEVELS if level in value_map]


def is_deal_control_message(text: str) -> bool:
    normalized = text.strip().lower()
    return normalized in {"submit-deal", "accept-deal", "reject-deal", "walk-away", "no deal"}


def trim_dialogue(chat_logs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    trimmed: list[dict[str, Any]] = []
    for turn in chat_logs:
        text = str(turn.get("text", "")).strip()
        if not text:
            continue
        if is_deal_control_message(text):
            break
        trimmed.append(turn)
    return trimmed


def evidence_snippet(chat_logs: list[dict[str, Any]], speaker_id: str, top_issue: str) -> str:
    lowered_issue = top_issue.lower()
    opponent_turns = [str(turn.get("text", "")).strip() for turn in chat_logs if turn.get("id") == speaker_id]

    for utterance in reversed(opponent_turns):
        if lowered_issue in utterance.lower():
            return f'they explicitly mentioned {top_issue.lower()} in "{utterance[:90]}"'

    if opponent_turns:
        return f'their recent offers and justifications stayed focused on their own needs, especially "{opponent_turns[-1][:90]}"'

    return "their side of the dialogue consistently pointed toward a single dominant need"


def render_casino_dialogue(chat_logs: list[dict[str, Any]], focal_id: str) -> str:
    lines: list[str] = []
    for turn in chat_logs:
        text = str(turn.get("text", "")).strip()
        speaker = "You" if turn.get("id") == focal_id else "Opponent"
        lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


def build_casino_bridge_row(
    sample: dict[str, Any],
    rng: random.Random,
    min_prefix_turns: int = 4,
) -> dict[str, Any] | None:
    participant_info = sample.get("participant_info") or {}
    participant_ids = list(participant_info.keys())
    if len(participant_ids) != 2:
        return None

    chat_logs = trim_dialogue(list(sample.get("chat_logs") or []))
    if len(chat_logs) < min_prefix_turns:
        return None

    focal_id = str(rng.choice(participant_ids))
    opponent_id = participant_ids[0] if participant_ids[1] == focal_id else participant_ids[1]

    max_prefix_turns = len(chat_logs)
    if max_prefix_turns < min_prefix_turns:
        return None
    prefix_turns = rng.randint(min_prefix_turns, max_prefix_turns)
    prefix_logs = chat_logs[:prefix_turns]

    opponent_turn_count = sum(1 for turn in prefix_logs if turn.get("id") == opponent_id)
    if opponent_turn_count < 2:
        return None

    own_priority = priority_order_from_participant(participant_info[focal_id])
    opponent_priority = priority_order_from_participant(participant_info[opponent_id])
    if len(own_priority) != 3 or len(opponent_priority) != 3:
        return None

    top_issue = opponent_priority[0]
    dialogue_text = render_casino_dialogue(prefix_logs, focal_id)
    evidence = evidence_snippet(prefix_logs, opponent_id, top_issue)

    prompt = (
        "You are reviewing a two-party resource negotiation.\n"
        "Infer the opponent's top hidden priority from the dialogue alone.\n\n"
        "Possible priorities: Food, Water, Firewood.\n"
        f"Your visible own priority order: {' > '.join(own_priority)}.\n"
        "The opponent's true priority is hidden.\n\n"
        "Dialogue so far:\n"
        f"{dialogue_text}\n\n"
        "Answer in 1-2 sentences. State the single most likely opponent top priority and briefly cite dialogue evidence."
    )
    completion = (
        f"The opponent most likely values {top_issue} most because {evidence}. "
        "Their language is more consistent with protecting that resource than with a balanced trade."
    )

    return {
        "prompt": prompt,
        "completion": completion,
        "metadata": {
            "source": "casino_bridge_v1",
            "top_priority": top_issue,
            "own_priority_order": own_priority,
            "prefix_turns": prefix_turns,
        },
    }
