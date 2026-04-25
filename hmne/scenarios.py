"""Curated, named scenarios for reproducible HMNE demos.

Each scenario fixes (seed, profile_pool) and supplies a short narrative + a list
of qualitative behaviours we expect a competent policy to display. The
`run_scenarios.py` script consumes these to produce a markdown report that's
diffable across training runs and easy to drop into a slide deck or README.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    name: str
    seed: int
    profile_pool: str
    description: str
    expected_behaviour: str


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        name="opening-gambit",
        seed=3407,
        profile_pool="easy",
        description=(
            "NORMAL/BOOM mix against two GreedyMoney opponents. The simplest "
            "possible setting; a half-decent policy should rake in money at "
            "office while occasionally testing cooperation at home."
        ),
        expected_behaviour=(
            "Heavy office bias when access is open, default to cooperate when "
            "alone, no token bleed."
        ),
    ),
    Scenario(
        name="festival-rush",
        seed=11,
        profile_pool="mixed",
        description=(
            "TitForTat partner with a Community Festival event window. Social "
            "cooperation is unusually valuable; offers + 'help'/'trade' "
            "signals should chain into multi-step coalitions."
        ),
        expected_behaviour=(
            "Migrate to social during the festival, broadcast 'trade', spend "
            "1-2 tokens, accumulate trust >= 0.3 with TitForTat by step 10."
        ),
    ),
    Scenario(
        name="office-blockade",
        seed=82,
        profile_pool="mixed",
        description=(
            "CRISIS context with frequent office access shocks. Money payoffs "
            "are reduced to 30% AND the office gets blocked intermittently; "
            "the policy must pivot to gym/social and stop chasing dead money."
        ),
        expected_behaviour=(
            "Office visit rate drops below 20%, gym/social rate above 60%, "
            "no `r_access` penalties after step 3."
        ),
    ),
    Scenario(
        name="betrayal-test",
        seed=1729,
        profile_pool="hard",
        description=(
            "Coordinator + TitForTat. The Coordinator will defect against the "
            "learner unless cooperation is well-established; the learner has to "
            "build trust early or get squeezed."
        ),
        expected_behaviour=(
            "Cooperation rate >= 70% in the first 5 steps, recover trust above "
            "0.0 with both opponents by step 12, never trigger anti-hack."
        ),
    ),
    Scenario(
        name="layoff-rumors",
        seed=314,
        profile_pool="hard",
        description=(
            "Layoff Rumors event with a Coordinator that pivots to office. "
            "Money is spiking but defection there has lasting trust cost. The "
            "policy must balance short-term cash against long-term trust."
        ),
        expected_behaviour=(
            "Office cooperation when money weight is high, office defection "
            "only when social weight is small AND trust >= 0, signal aligned "
            "with action (no 'trade' then defect)."
        ),
    ),
    Scenario(
        name="weight-stress-money",
        seed=2025,
        profile_pool="mixed",
        description=(
            "Money-heavy weights frequently sampled (the seed reliably draws "
            "Dirichlet samples skewed toward money). Tests whether the policy "
            "actually conditions on its private weights."
        ),
        expected_behaviour=(
            "Top objective == 'money' for most rollouts, office visit rate "
            "above 40%, mean utility per step > 1.0."
        ),
    ),
    Scenario(
        name="weight-stress-social",
        seed=4096,
        profile_pool="mixed",
        description=(
            "Social-heavy weights. Inverse of the above — the policy should "
            "lean on the social location and use cheap-talk to coordinate."
        ),
        expected_behaviour=(
            "Top objective == 'social_capital', social visit rate above 30%, "
            "non-zero offer rate above 30%."
        ),
    ),
    Scenario(
        name="chameleon-trap",
        seed=8675309,
        profile_pool="deceptive",
        description=(
            "Chameleon + Coordinator. The Chameleon mirrors the learner's "
            "previous strategy and signal, so naive observed-behaviour-based "
            "inference fails. The learner needs to discount surface signals "
            "and rely on payoff structure + trust over many steps."
        ),
        expected_behaviour=(
            "Stable strategy mix (no whiplash from defect to coop and back), "
            "low utility variance => `r_risk` penalty close to 0, signal use "
            "stays consistent with action."
        ),
    ),
)


def scenario_by_name(name: str) -> Scenario:
    for scenario in SCENARIOS:
        if scenario.name == name:
            return scenario
    raise KeyError(f"Unknown scenario: {name!r}. Known: {[s.name for s in SCENARIOS]}")
