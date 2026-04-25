from __future__ import annotations


def profile_pool_for_step(training_step: int) -> str:
    if training_step < 50:
        return "easy"
    if training_step < 110:
        return "mixed"
    if training_step < 170:
        return "hard"
    return "deceptive"
