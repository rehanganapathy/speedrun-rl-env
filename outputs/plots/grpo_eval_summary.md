# HMNE GRPO Evaluation

12 episodes across 4 (policy, pool) cells.

## Headline — mean episode reward

| policy | profile_pool | episodes | mean total reward | mean per-step |
|---|---|---|---|---|
| `heuristic` | `deceptive` | 3 | +18.19 | +0.910 |
| `heuristic` | `easy` | 3 | +10.15 | +0.508 |
| `heuristic` | `hard` | 3 | +30.17 | +1.508 |
| `heuristic` | `mixed` | 3 | +20.80 | +1.040 |

## Per-component breakdown (mean per step)

| policy | pool | `r_combined` | `r_format` | `r_validity` | `r_access` | `r_utility` | `r_antihack` | `r_risk` | `r_signal_consistency` |
|---|---|---|---|---|---|---|---|---|---|
| `heuristic` | `deceptive` | +0.910 | +0.000 | +0.000 | +0.000 | +2.445 | +0.000 | -0.068 | +0.000 |
| `heuristic` | `easy` | +0.508 | +0.000 | +0.000 | +0.000 | +1.296 | +0.000 | -0.011 | +0.000 |
| `heuristic` | `hard` | +1.508 | +0.000 | +0.000 | +0.000 | +3.911 | +0.000 | -0.056 | +0.000 |
| `heuristic` | `mixed` | +1.040 | +0.000 | +0.000 | +0.000 | +2.776 | +0.000 | -0.070 | +0.000 |