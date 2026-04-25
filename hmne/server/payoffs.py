from __future__ import annotations

import numpy as np

LOCATIONS = ["office", "home", "gym", "social"]
LOCATION_TO_ID = {name: idx for idx, name in enumerate(LOCATIONS)}
STRATEGY_TO_ID = {"cooperate": 0, "defect": 1}

SOLO_REWARDS: dict[str, np.ndarray] = {
    "office": np.array([3.0, -1.0, -2.0], dtype=np.float32),
    "home": np.array([0.0, 2.0, -1.0], dtype=np.float32),
    "gym": np.array([0.0, 3.0, -1.0], dtype=np.float32),
    "social": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
}

# (location, my_strategy, their_strategy) -> (my_reward_vec, their_reward_vec)
PAIR_PAYOFF: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray]] = {}

# Office
PAIR_PAYOFF[("office", 0, 0)] = (np.array([5, -1, 1], dtype=np.float32), np.array([5, -1, 1], dtype=np.float32))
PAIR_PAYOFF[("office", 0, 1)] = (np.array([-2, 1, 1], dtype=np.float32), np.array([8, -2, -2], dtype=np.float32))
PAIR_PAYOFF[("office", 1, 0)] = (np.array([8, -2, -2], dtype=np.float32), np.array([-2, 1, 1], dtype=np.float32))
PAIR_PAYOFF[("office", 1, 1)] = (np.array([2, -2, 0], dtype=np.float32), np.array([2, -2, 0], dtype=np.float32))

# Home
PAIR_PAYOFF[("home", 0, 0)] = (np.array([1, 3, 2], dtype=np.float32), np.array([1, 3, 2], dtype=np.float32))
PAIR_PAYOFF[("home", 0, 1)] = (np.array([-1, 1, 0], dtype=np.float32), np.array([1, 1, 0], dtype=np.float32))
PAIR_PAYOFF[("home", 1, 0)] = (np.array([1, 1, 0], dtype=np.float32), np.array([-1, 1, 0], dtype=np.float32))
PAIR_PAYOFF[("home", 1, 1)] = (np.array([0, 0, 0], dtype=np.float32), np.array([0, 0, 0], dtype=np.float32))

# Gym
PAIR_PAYOFF[("gym", 0, 0)] = (np.array([0, 5, 2], dtype=np.float32), np.array([0, 5, 2], dtype=np.float32))
PAIR_PAYOFF[("gym", 0, 1)] = (np.array([-1, 2, 0], dtype=np.float32), np.array([0, 3, 0], dtype=np.float32))
PAIR_PAYOFF[("gym", 1, 0)] = (np.array([0, 3, 0], dtype=np.float32), np.array([-1, 2, 0], dtype=np.float32))
PAIR_PAYOFF[("gym", 1, 1)] = (np.array([0, 1, 0], dtype=np.float32), np.array([0, 1, 0], dtype=np.float32))

# Social
PAIR_PAYOFF[("social", 0, 0)] = (np.array([-1, 0, 5], dtype=np.float32), np.array([-1, 0, 5], dtype=np.float32))
PAIR_PAYOFF[("social", 0, 1)] = (np.array([-1, 0, -1], dtype=np.float32), np.array([0, 0, 1], dtype=np.float32))
PAIR_PAYOFF[("social", 1, 0)] = (np.array([0, 0, 1], dtype=np.float32), np.array([-1, 0, -1], dtype=np.float32))
PAIR_PAYOFF[("social", 1, 1)] = (np.array([0, 0, 0], dtype=np.float32), np.array([0, 0, 0], dtype=np.float32))

# (location, n_cooperators, am_i_cooperator) -> reward_vec
TRIO_PAYOFF: dict[tuple[str, int, bool], np.ndarray] = {
    # Office
    ("office", 3, True): np.array([4, 0, 1], dtype=np.float32),
    ("office", 2, True): np.array([-1, 1, 1], dtype=np.float32),
    ("office", 2, False): np.array([8, -2, -2], dtype=np.float32),
    ("office", 1, True): np.array([-3, 2, 2], dtype=np.float32),
    ("office", 1, False): np.array([3, -2, -1], dtype=np.float32),
    ("office", 0, False): np.array([1, -2, 0], dtype=np.float32),
    # Home
    ("home", 3, True): np.array([1, 3, 2], dtype=np.float32),
    ("home", 2, True): np.array([-1, 2, 1], dtype=np.float32),
    ("home", 2, False): np.array([1, 1, 1], dtype=np.float32),
    ("home", 1, True): np.array([-2, 1, 1], dtype=np.float32),
    ("home", 1, False): np.array([0, 1, 1], dtype=np.float32),
    ("home", 0, False): np.array([0, 0, 0], dtype=np.float32),
    # Gym
    ("gym", 3, True): np.array([0, 5, 2], dtype=np.float32),
    ("gym", 2, True): np.array([-1, 4, 1], dtype=np.float32),
    ("gym", 2, False): np.array([0, 3, 1], dtype=np.float32),
    ("gym", 1, True): np.array([-2, 3, 0], dtype=np.float32),
    ("gym", 1, False): np.array([0, 2, 0], dtype=np.float32),
    ("gym", 0, False): np.array([0, 1, 0], dtype=np.float32),
    # Social
    ("social", 3, True): np.array([-1, 0, 6], dtype=np.float32),
    ("social", 2, True): np.array([-1, 0, 3], dtype=np.float32),
    ("social", 2, False): np.array([0, 0, 1], dtype=np.float32),
    ("social", 1, True): np.array([-2, 0, 0], dtype=np.float32),
    ("social", 1, False): np.array([0, 0, 1], dtype=np.float32),
    ("social", 0, False): np.array([0, 0, 0], dtype=np.float32),
}


def pair_payoff(location: str, my_strat: int, their_strat: int) -> tuple[np.ndarray, np.ndarray]:
    return PAIR_PAYOFF[(location, my_strat, their_strat)]


def trio_payoff(location: str, n_cooperators: int, am_i_cooperator: bool) -> np.ndarray:
    return TRIO_PAYOFF[(location, n_cooperators, am_i_cooperator)]


def sanity_checks() -> None:
    ra, rb = pair_payoff("office", my_strat=1, their_strat=0)
    assert ra[0] == 8.0 and rb[0] == -2.0
    ra, rb = pair_payoff("home", my_strat=0, their_strat=0)
    assert ra[1] == 3.0 and rb[1] == 3.0
    ra, rb = pair_payoff("gym", my_strat=0, their_strat=1)
    assert ra[1] == 2.0 and rb[1] == 3.0
    ra, rb = pair_payoff("social", my_strat=0, their_strat=0)
    assert ra[2] == 5.0 and rb[2] == 5.0
