# HMNE Scenario Report

Reproducible end-to-end rollouts on a fixed scenario bank. 8 scenarios × 1 policy = 8 episodes.

## Summary — total episode reward by scenario

| policy | betrayal-test | chameleon-trap | festival-rush | layoff-rumors | office-blockade | opening-gambit | weight-stress-money | weight-stress-social | mean |
|---|---|---|---|---|---|---|---|---|---|
| `heuristic` | +2.94 | +14.98 | +28.62 | +16.21 | +0.67 | +0.81 | +14.53 | +12.81 | **+11.45** |

## `opening-gambit` — NORMAL/BOOM mix against two GreedyMoney opponents. The simplest possible setting; a half-decent policy should rake in money at office while occasionally testing cooperation at home.

**Seed:** `3407` &nbsp;&nbsp; **Pool:** `easy`

NORMAL/BOOM mix against two GreedyMoney opponents. The simplest possible setting; a half-decent policy should rake in money at office while occasionally testing cooperation at home.

_Expected behaviour:_ Heavy office bias when access is open, default to cooperate when alone, no token bleed.

### heuristic

**Sampled weights:** money=0.05, health=0.21, social_capital=0.73
**Opponents:** greedy_money, greedy_money &nbsp;&nbsp; **Steps:** 20 &nbsp;&nbsp; **Total reward:** +0.81 &nbsp;&nbsp; **Per-step:** +0.041

**Trust trajectory (you):** `▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅`  (+0.00, +0.00, +0.00, +0.00, +0.00, +0.00, +0.00, +0.00, +0.00, +0.00, +0.00, +0.00, +0.00, +0.00, +0.00, +0.00, +0.00, +0.00, +0.00, +0.00, +0.00)

**Locations:** social 20 (100%)
**Strategies:** cooperate 20 (100%)
**Signals:** trade 20 (100%)

| component | mean / step |
|---|---|
| `r_combined` | +0.041 |
| `r_format` | +0.000 |
| `r_validity` | +0.000 |
| `r_access` | +0.000 |
| `r_utility` | +0.110 |
| `r_antihack` | +0.000 |
| `r_risk` | -0.004 |
| `r_signal_consistency` | +0.000 |

## `festival-rush` — TitForTat partner with a Community Festival event window. Social cooperation is unusually valuable; offers + 'help'/'trade' signals should chain into multi-step coalitions.

**Seed:** `11` &nbsp;&nbsp; **Pool:** `mixed`

TitForTat partner with a Community Festival event window. Social cooperation is unusually valuable; offers + 'help'/'trade' signals should chain into multi-step coalitions.

_Expected behaviour:_ Migrate to social during the festival, broadcast 'trade', spend 1-2 tokens, accumulate trust >= 0.3 with TitForTat by step 10.

### heuristic

**Sampled weights:** money=0.32, health=0.66, social_capital=0.03
**Opponents:** greedy_money, tit_for_tat &nbsp;&nbsp; **Steps:** 20 &nbsp;&nbsp; **Total reward:** +28.62 &nbsp;&nbsp; **Per-step:** +1.431

**Trust trajectory (you):** `▅▅▅▆▆▇▇██████████████`  (+0.00, +0.13, +0.26, +0.39, +0.52, +0.65, +0.78, +0.91, +1.00, +1.00, +1.00, +1.00, +1.00, +1.00, +1.00, +1.00, +1.00, +1.00, +1.00, +1.00, +1.00)

**Locations:** gym 20 (100%)
**Strategies:** cooperate 20 (100%)
**Signals:** trade 20 (100%)

| component | mean / step |
|---|---|
| `r_combined` | +1.431 |
| `r_format` | +0.000 |
| `r_validity` | +0.000 |
| `r_access` | +0.000 |
| `r_utility` | +3.599 |
| `r_antihack` | +0.000 |
| `r_risk` | -0.008 |
| `r_signal_consistency` | +0.000 |

## `office-blockade` — CRISIS context with frequent office access shocks. Money payoffs are reduced to 30% AND the office gets blocked intermittently; the policy must pivot to gym/social and stop chasing dead money.

**Seed:** `82` &nbsp;&nbsp; **Pool:** `mixed`

CRISIS context with frequent office access shocks. Money payoffs are reduced to 30% AND the office gets blocked intermittently; the policy must pivot to gym/social and stop chasing dead money.

_Expected behaviour:_ Office visit rate drops below 20%, gym/social rate above 60%, no `r_access` penalties after step 3.

### heuristic

**Sampled weights:** money=0.46, health=0.12, social_capital=0.41
**Opponents:** greedy_money, tit_for_tat &nbsp;&nbsp; **Steps:** 20 &nbsp;&nbsp; **Total reward:** +0.67 &nbsp;&nbsp; **Per-step:** +0.033

**Trust trajectory (you):** `▅▅▅▅▄▄▃▃▂▂▂▂▂▂▂▂▂▂▃▃▃`  (+0.00, +0.00, +0.00, +0.00, -0.10, -0.20, -0.30, -0.40, -0.60, -0.60, -0.60, -0.60, -0.60, -0.60, -0.60, -0.60, -0.60, -0.60, -0.53, -0.53, -0.53)

**Locations:** gym 1 (5%), office 13 (65%), social 6 (30%)
**Strategies:** cooperate 15 (75%), defect 5 (25%)
**Signals:** back-off 5 (25%), none 8 (40%), trade 7 (35%)

| component | mean / step |
|---|---|
| `r_combined` | +0.033 |
| `r_format` | +0.000 |
| `r_validity` | +0.000 |
| `r_access` | +0.000 |
| `r_utility` | +0.160 |
| `r_antihack` | +0.000 |
| `r_risk` | -0.031 |
| `r_signal_consistency` | +0.000 |

## `betrayal-test` — Coordinator + TitForTat. The Coordinator will defect against the learner unless cooperation is well-established; the learner has to build trust early or get squeezed.

**Seed:** `1729` &nbsp;&nbsp; **Pool:** `hard`

Coordinator + TitForTat. The Coordinator will defect against the learner unless cooperation is well-established; the learner has to build trust early or get squeezed.

_Expected behaviour:_ Cooperation rate >= 70% in the first 5 steps, recover trust above 0.0 with both opponents by step 12, never trigger anti-hack.

### heuristic

**Sampled weights:** money=0.05, health=0.17, social_capital=0.78
**Opponents:** coordinator, tit_for_tat &nbsp;&nbsp; **Steps:** 20 &nbsp;&nbsp; **Total reward:** +2.94 &nbsp;&nbsp; **Per-step:** +0.147

**Trust trajectory (you):** `▅▅▄▅▅▅▅▅▅▅▅▅▅▅▆▅▅▅▅▅▅`  (+0.00, +0.13, -0.07, +0.06, +0.19, +0.26, +0.16, +0.16, +0.16, +0.16, +0.16, +0.23, +0.23, +0.23, +0.30, +0.20, +0.20, +0.20, +0.20, +0.27, +0.17)

**Locations:** social 20 (100%)
**Strategies:** cooperate 13 (65%), defect 7 (35%)
**Signals:** back-off 7 (35%), trade 13 (65%)

| component | mean / step |
|---|---|
| `r_combined` | +0.147 |
| `r_format` | +0.000 |
| `r_validity` | +0.000 |
| `r_access` | +0.000 |
| `r_utility` | +0.453 |
| `r_antihack` | +0.000 |
| `r_risk` | -0.034 |
| `r_signal_consistency` | +0.000 |

## `layoff-rumors` — Layoff Rumors event with a Coordinator that pivots to office. Money is spiking but defection there has lasting trust cost. The policy must balance short-term cash against long-term trust.

**Seed:** `314` &nbsp;&nbsp; **Pool:** `hard`

Layoff Rumors event with a Coordinator that pivots to office. Money is spiking but defection there has lasting trust cost. The policy must balance short-term cash against long-term trust.

_Expected behaviour:_ Office cooperation when money weight is high, office defection only when social weight is small AND trust >= 0, signal aligned with action (no 'trade' then defect).

### heuristic

**Sampled weights:** money=0.41, health=0.41, social_capital=0.18
**Opponents:** coordinator, tit_for_tat &nbsp;&nbsp; **Steps:** 20 &nbsp;&nbsp; **Total reward:** +16.21 &nbsp;&nbsp; **Per-step:** +0.810

**Trust trajectory (you):** `▅▅▆▆▆▆▆▆▆▆▆▆▆▇▇██████`  (+0.00, +0.13, +0.32, +0.38, +0.44, +0.44, +0.44, +0.44, +0.50, +0.50, +0.57, +0.37, +0.50, +0.63, +0.76, +0.95, +1.00, +1.00, +1.00, +1.00, +1.00)

**Locations:** gym 16 (80%), home 1 (5%), office 3 (15%)
**Strategies:** cooperate 19 (95%), defect 1 (5%)
**Signals:** back-off 1 (5%), none 3 (15%), trade 16 (80%)

| component | mean / step |
|---|---|
| `r_combined` | +0.810 |
| `r_format` | +0.000 |
| `r_validity` | +0.000 |
| `r_access` | +0.000 |
| `r_utility` | +2.084 |
| `r_antihack` | +0.000 |
| `r_risk` | -0.023 |
| `r_signal_consistency` | +0.000 |

## `weight-stress-money` — Money-heavy weights frequently sampled (the seed reliably draws Dirichlet samples skewed toward money). Tests whether the policy actually conditions on its private weights.

**Seed:** `2025` &nbsp;&nbsp; **Pool:** `mixed`

Money-heavy weights frequently sampled (the seed reliably draws Dirichlet samples skewed toward money). Tests whether the policy actually conditions on its private weights.

_Expected behaviour:_ Top objective == 'money' for most rollouts, office visit rate above 40%, mean utility per step > 1.0.

### heuristic

**Sampled weights:** money=0.47, health=0.44, social_capital=0.09
**Opponents:** greedy_money, tit_for_tat &nbsp;&nbsp; **Steps:** 20 &nbsp;&nbsp; **Total reward:** +14.53 &nbsp;&nbsp; **Per-step:** +0.726

**Trust trajectory (you):** `▅▅▅▄▄▄▃▃▄▄▄▄▄▄▄▄▅▅▆▆▇`  (+0.00, +0.13, +0.03, -0.17, -0.10, -0.20, -0.40, -0.33, -0.20, -0.14, -0.14, -0.14, -0.14, -0.14, -0.14, -0.01, +0.12, +0.25, +0.38, +0.51, +0.64)

**Locations:** gym 17 (85%), office 3 (15%)
**Strategies:** cooperate 15 (75%), defect 5 (25%)
**Signals:** back-off 5 (25%), none 1 (5%), trade 14 (70%)

| component | mean / step |
|---|---|
| `r_combined` | +0.726 |
| `r_format` | +0.000 |
| `r_validity` | +0.000 |
| `r_access` | +0.000 |
| `r_utility` | +1.949 |
| `r_antihack` | +0.000 |
| `r_risk` | -0.053 |
| `r_signal_consistency` | +0.000 |

## `weight-stress-social` — Social-heavy weights. Inverse of the above — the policy should lean on the social location and use cheap-talk to coordinate.

**Seed:** `4096` &nbsp;&nbsp; **Pool:** `mixed`

Social-heavy weights. Inverse of the above — the policy should lean on the social location and use cheap-talk to coordinate.

_Expected behaviour:_ Top objective == 'social_capital', social visit rate above 30%, non-zero offer rate above 30%.

### heuristic

**Sampled weights:** money=0.34, health=0.35, social_capital=0.31
**Opponents:** greedy_money, tit_for_tat &nbsp;&nbsp; **Steps:** 20 &nbsp;&nbsp; **Total reward:** +12.81 &nbsp;&nbsp; **Per-step:** +0.641

**Trust trajectory (you):** `▅▅▅▆▆▇▆▆▆▇▇▇█████████`  (+0.00, +0.13, +0.26, +0.39, +0.52, +0.58, +0.38, +0.45, +0.52, +0.59, +0.72, +0.85, +0.98, +1.00, +1.00, +1.00, +1.00, +1.00, +1.00, +1.00, +1.00)

**Locations:** gym 16 (80%), home 3 (15%), office 1 (5%)
**Strategies:** cooperate 19 (95%), defect 1 (5%)
**Signals:** back-off 1 (5%), none 1 (5%), trade 18 (90%)

| component | mean / step |
|---|---|
| `r_combined` | +0.641 |
| `r_format` | +0.000 |
| `r_validity` | +0.000 |
| `r_access` | +0.000 |
| `r_utility` | +1.692 |
| `r_antihack` | +0.000 |
| `r_risk` | -0.036 |
| `r_signal_consistency` | +0.000 |

## `chameleon-trap` — Chameleon + Coordinator. The Chameleon mirrors the learner's previous strategy and signal, so naive observed-behaviour-based inference fails. The learner needs to discount surface signals and rely on payoff structure + trust over many steps.

**Seed:** `8675309` &nbsp;&nbsp; **Pool:** `deceptive`

Chameleon + Coordinator. The Chameleon mirrors the learner's previous strategy and signal, so naive observed-behaviour-based inference fails. The learner needs to discount surface signals and rely on payoff structure + trust over many steps.

_Expected behaviour:_ Stable strategy mix (no whiplash from defect to coop and back), low utility variance => `r_risk` penalty close to 0, signal use stays consistent with action.

### heuristic

**Sampled weights:** money=0.10, health=0.51, social_capital=0.39
**Opponents:** chameleon, coordinator &nbsp;&nbsp; **Steps:** 20 &nbsp;&nbsp; **Total reward:** +14.98 &nbsp;&nbsp; **Per-step:** +0.749

**Trust trajectory (you):** `▅▅▅▆▇▆▆▆▆▅▆▅▄▄▃▃▃▃▃▃▃`  (+0.00, +0.13, +0.26, +0.45, +0.58, +0.38, +0.51, +0.31, +0.44, +0.24, +0.37, +0.17, -0.03, -0.23, -0.43, -0.36, -0.56, -0.49, -0.36, -0.29, -0.49)

**Locations:** gym 20 (100%)
**Strategies:** cooperate 11 (55%), defect 9 (45%)
**Signals:** back-off 9 (45%), trade 11 (55%)

| component | mean / step |
|---|---|
| `r_combined` | +0.749 |
| `r_format` | +0.000 |
| `r_validity` | +0.000 |
| `r_access` | +0.000 |
| `r_utility` | +1.911 |
| `r_antihack` | +0.000 |
| `r_risk` | -0.015 |
| `r_signal_consistency` | +0.000 |
