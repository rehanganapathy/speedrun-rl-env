# Hidden-Motives Negotiation Environment (HMNE)

**A Multi-Objective, Multi-Agent RL Environment built on OpenEnv**

---

**Status:** Design v2.0 (hackathon-aligned)
**Target:** OpenEnv Hackathon (Apr 2026) submission
**Framework:** OpenEnv 0.1 + TRL (GRPO) + Unsloth
**Agent:** Small instruction-tuned LLM (text actions, verifiable rewards)
**Estimated build time:** 24–32 hours, 3–4 person team

---

## 1. Executive Summary

HMNE is a reinforcement learning environment in which a single learning agent shares a small world with two scripted opponents. Each agent — including the learner — has a **private, multi-dimensional preference vector** over objectives like money, health, and social capital. Each timestep, agents independently choose a location to inhabit and a strategy to deploy if they meet others. The strategic interest of the environment comes from four properties:

1. **Multi-objective rewards.** Each interaction returns a reward *vector*, not a scalar. The learner's scalar utility is the dot product of the reward vector with its private weights. Different weight vectors imply different optimal policies in the same world.
2. **Hidden motives.** The learner does not know its opponents' weight vectors. It must infer them from observed behavior and adapt its play accordingly.
3. **Emergent coalition dynamics.** With three agents and shared locations, two-against-one patterns arise naturally from the payoff structure. The learner must detect, exploit, or counter these patterns.
4. **Non-stationary world context.** A global regime (`NORMAL`, `BOOM`, `CRISIS`) modulates payoffs across all locations, and per-agent access shocks can block specific locations for specific agents. The optimal policy is a function of *both* the agent's private weights *and* the current regime, and agents must adapt to regime changes within an episode.
5. **Layered events, reputation, and signals.** A deterministic event deck temporarily reshapes location-specific payoff vectors, trust scores track cooperation and betrayal, and the learner receives public event text plus a noisy private signal. The action schema stays small, but each action now sits inside a richer strategic state.

The environment is designed to be OpenEnv-native: it ships as a FastAPI server in a Docker container, deployed to a Hugging Face Space, and exposes the standard `step` / `reset` / `state` API. The reference agent is a small instruction-tuned LLM (e.g., Llama-3.2-3B or Qwen-2.5-3B) that emits text actions in a structured JSON format. Training uses **GRPO via TRL with Unsloth** for memory and throughput efficiency. Rewards are decomposed into multiple independent verifiable checks (RLVR style) — format compliance, action validity, scalar utility, and anti-hacking signals — combined with weighted summation.

The hackathon judge experience is: open the Hugging Face Space, see the env running, click through to the linked Colab notebook, watch the training plots rise, read the README's before/after rollouts, and watch the < 2 minute video walkthrough.

---

## 2. Motivation and Design Constraints

### 2.1 Why this environment

Most RL environments optimize a scalar reward, encode preferences uniformly across all agents, and either lack other agents or treat them as interchangeable. Real-world strategic settings violate all three assumptions: humans optimize bundles of competing goals, different people care about different things, and we routinely encounter actors whose objectives we have to *infer* from what they do. HMNE is a minimal but non-trivial sandbox for exactly that problem.

### 2.2 Why OpenEnv

OpenEnv standardizes the agent–environment interface around three calls — `reset`, `step`, `state` — and runs each environment as a containerized HTTP service. This forces a clean separation between environment logic and agent logic, makes the environment trivially shareable on the Hugging Face Hub, and integrates with multiple RL training frameworks without rewrites.

### 2.3 Why Path A (single learner, scripted opponents)

OpenEnv's `step` API is fundamentally single-agent: one action in, one observation out. Multi-agent self-play is possible only by treating the env as a "match server" and rotating control externally, which fights the framework. The cleaner approach — and the one this document specifies — is to make the *other* agents part of the environment. The learner sees them as part of the world. This means:

- **Pro:** Clean OpenEnv compliance, fast training, deterministic reproducibility, easy to ship as a Hugging Face Space.
- **Pro:** Hidden motives are *literally* hidden (inside the env process), not just notionally.
- **Con:** Opponents do not learn during training. Coalition behavior is scripted, not emergent from co-adaptation.

Self-play is a worthwhile follow-up but is out of scope for v1.0.

### 2.4 Out of scope

- Custom-built (non-LLM) policies. The reference agent is an LLM; non-LLM agents may interact with the env via the OpenEnv client but are not the focus.
- Continuous action spaces
- Variable agent counts (`N` is fixed at 3 for v1.0)
- Explicit communication channels between agents
- Side-payments or binding contracts
- Endogenous context dynamics (context transitions are exogenous in v1.0; agents cannot cause crises or booms)
- Multi-step reasoning visible to the env. The agent may use chain-of-thought internally but the env reads only the final `<action>...</action>` block.

---

## 3. Environment Specification

### 3.1 World

- **Agents:** 3, indexed `{0, 1, 2}`. Agent 0 is the learner; agents 1 and 2 are scripted.
- **Locations:** 4 — `office`, `home`, `gym`, `social`.
- **Objectives:** 3 reward dimensions — `money`, `health`, `social_capital`.
- **Episode length:** `T = 20` timesteps.
- **Strategies (per interaction):** 2 — `cooperate` (0), `defect` (1).

### 3.2 Per-step flow

1. The world context evolves per the transition rule in §3.8 (may stay the same or shift).
2. Per-agent access shocks are sampled per §3.9 (a layoff under `CRISIS`, for example, may block an agent's `office` access).
3. Learner submits an action via `step(action)`. Action is `(location, strategy)`. If the chosen location is blocked for the learner, the action is treated per the policy in §3.9.
4. Scripted opponents independently choose their own `(location, strategy)` based on the public history, the current context, and their own access mask.
5. Agents are grouped by their *effective* location (post-blocking).
6. For each group, the payoff resolver computes a 3-dimensional **base** reward vector for each present agent (see §3.4), then applies the current context modifier (see §3.8) and any active event-card modifier.
7. Cooperation, defection, and token offers update trust/reputation scores. Opponents can use these scores in later decisions.
8. The learner's scalar utility this step is `dot(weights_learner, modulated_reward_vec_learner)`.
9. Histories are updated. Strategies are revealed only between agents that were co-located. The context, access-mask, event, offer, and trust histories are exposed through the observation/prompt.
10. The environment returns an `HMObservation`.

### 3.3 Weight sampling

At `reset`, all three agents' weight vectors are sampled. The learner's weights are sampled from a Dirichlet distribution with concentration `α = [1, 1, 1]` (uniform over the simplex). Opponents' weights are tied to their profile — see §4.

### 3.4 Base payoff structure

Payoffs depend on (a) which location, (b) how many agents are present, and (c) the strategy each chose. All payoffs are 3-vectors in `[money, health, social_capital]` space. The values listed below are **base payoffs** in the `NORMAL` context; they are multiplicatively modulated by the context modifiers defined in §3.8.

#### 3.4.1 Solo payoffs (1 agent in a location)

| Location | money | health | social_capital |
| -------- | ----: | -----: | -------------: |
| office   |  +3.0 |   −1.0 |           −2.0 |
| home     |   0.0 |   +2.0 |           −1.0 |
| gym      |   0.0 |   +3.0 |           −1.0 |
| social   |  −1.0 |    0.0 |            0.0 |

Rationale: working alone earns money but is socially and physically costly. Home and gym build health solo. Being alone in a "social" venue is mildly negative — the venue's value requires others.

#### 3.4.2 Pair payoffs (2 agents in a location)

Each location has a 2×2 strategy matrix yielding `(reward_vec_a, reward_vec_b)` for the two present agents. The structures differ by location to create environment-specific incentives.

**Office** (public-goods structure, money-heavy):

| my \ their | cooperate               | defect                  |
| ---------- | ----------------------- | ----------------------- |
| cooperate  | (+5,−1,+1) / (+5,−1,+1) | (−2,+1,+1) / (+8,−2,−2) |
| defect     | (+8,−2,−2) / (−2,+1,+1) | (+2,−2, 0) / (+2,−2, 0) |

**Home** (low-stakes coordination, health-heavy):

| my \ their | cooperate               | defect                  |
| ---------- | ----------------------- | ----------------------- |
| cooperate  | (+1,+3,+2) / (+1,+3,+2) | (−1,+1, 0) / (+1,+1, 0) |
| defect     | (+1,+1, 0) / (−1,+1, 0) | ( 0, 0, 0) / ( 0, 0, 0) |

**Gym** (mutual benefit when cooperating, cheap defection):

| my \ their | cooperate               | defect                  |
| ---------- | ----------------------- | ----------------------- |
| cooperate  | ( 0,+5,+2) / ( 0,+5,+2) | (−1,+2, 0) / ( 0,+3, 0) |
| defect     | ( 0,+3, 0) / (−1,+2, 0) | ( 0,+1, 0) / ( 0,+1, 0) |

**Social** (pure coordination, social_capital-heavy):

| my \ their | cooperate               | defect                  |
| ---------- | ----------------------- | ----------------------- |
| cooperate  | (−1, 0,+5) / (−1, 0,+5) | (−1, 0,−1) / ( 0, 0,+1) |
| defect     | ( 0, 0,+1) / (−1, 0,−1) | ( 0, 0, 0) / ( 0, 0, 0) |

#### 3.4.3 Trio payoffs (3 agents in a location)

Three-player public-goods game. Let `c` = number of cooperators among the three (so `c ∈ {0,1,2,3}`). Each agent's reward depends on `c` and on whether *they* cooperated.

For **office** (illustrative; analogous tables for other locations):

| c (cooperators) | cooperator reward | defector reward |
| --------------: | ----------------- | --------------- |
|               3 | (+4,+0,+1)        | —               |
|               2 | (−1,+1,+1)        | (+8,−2,−2)      |
|               1 | (−3,+2,+2)        | (+3,−2,−1)      |
|               0 | —                 | (+1,−2, 0)      |

The qualitative pattern: defectors profit more when others cooperate, but mass defection collapses everyone's payoff.

### 3.5 Action space

The action is a **text string** containing a JSON object inside `<action>...</action>` tags. The env parses this string; malformed actions trigger format-compliance penalties (§3.10) and are redirected to a default action (`location=home, strategy=cooperate`).

**Schema:**

```
<action>
{"location": "<office|home|gym|social>", "strategy": "<cooperate|defect>"}
</action>
```

**Optional reasoning before the action:** The agent may emit free text (chain-of-thought, observations, plans) before the `<action>` block. This text is ignored by the env's state machine but is captured in logs and may be used by separate text-based reward functions (§3.10.4).

**Parsing rules:**

1. The env regex-extracts the *last* `<action>...</action>` block. Multiple blocks → only the last counts.
2. JSON parse the contents. On failure → format penalty, default action.
3. Validate `location` is one of the four allowed strings; `strategy` is one of the two. On failure → validity penalty, default action.
4. If the chosen location is in the agent's `access_mask` as blocked → access penalty (per §3.9.3), redirect to `home`.

This text interface is what makes the environment usable with TRL/GRPO out of the box: the rollout is a string, the reward is a number, and the trainer doesn't need a custom action head on the model.

### 3.6 Observation space

Observations have **two equivalent forms**:

1. **Structured form** — the canonical OpenEnv dataclass returned over HTTP, used for logging, evaluation, and any non-LLM client.
2. **Rendered prompt form** — a templated text string built from the dataclass, fed to the LLM agent as user-turn input.

#### 3.6.1 Structured form

The learner sees its own private weights, the public interaction history, and the world's context history. Other agents' strategies are revealed for steps in which the learner was co-located with them; otherwise they are masked. Context and access masks are public (everyone sees them).

```
HMObservation:
  own_weights:           List[float]              # length 3
  location_history:      List[List[int]]          # T_so_far × 3
  strategy_history:      List[List[int]]          # T_so_far × 3, with -1 for unobserved
  reward_vec_history:    List[List[float]]        # T_so_far × 3 (own only)
  context:               int                      # 0=NORMAL, 1=BOOM, 2=CRISIS
  context_history:       List[int]                # T_so_far
  access_mask:           List[bool]               # length 4, agent's currently valid locations
  access_mask_history:   List[List[List[bool]]]   # T_so_far × 3 × 4 (public)
  timestep:              int
  max_timesteps:         int
  n_agents:              int = 3
  n_locations:           int = 4
  n_objectives:          int = 3
  n_contexts:            int = 3
  done:                  bool
  reward:                float                    # scalar utility this step
  rendered_prompt:       str                      # see 3.6.2
```

#### 3.6.2 Rendered prompt form

The env ships a Jinja2-style template that converts the structured observation into a compact text prompt. The prompt has three sections — system rules, current state, and history — followed by an action request:

```
You are Agent 0 in a 3-agent strategic environment with hidden preferences.

YOUR PRIVATE WEIGHTS (only you can see these):
  money: 0.62  health: 0.21  social_capital: 0.17

CURRENT WORLD STATE:
  Step: 7 / 20
  Context: CRISIS (money payoffs reduced to 30%, social_capital boosted 50%)
  Your access this step: office=BLOCKED, home=ok, gym=ok, social=ok

RECENT HISTORY (last 3 steps shown):
  Step 4 | NORMAL | you: home/coop  agent1: office/?  agent2: home/defect
          your reward vec: [+1, +1, 0]  utility: +0.83
  Step 5 | NORMAL | you: office/coop  agent1: office/defect  agent2: gym/?
          your reward vec: [-2, +1, +1]  utility: -1.07
  Step 6 | CRISIS | you: gym/coop  agent1: social/?  agent2: home/?
          your reward vec: [0, +3, -1]  utility: +0.46

OBSERVED OPPONENT BEHAVIOR (cumulative):
  agent1: 4 visits to office, 1 social, 0 home, 1 gym; defected 3/3 when observed
  agent2: 2 home, 2 gym, 1 office, 0 social; cooperated 2/2 when observed

Choose your action for this step. You must output exactly one <action> block.
Format: <action>{"location": "...", "strategy": "..."}</action>
```

Templating choices:

- Show only the last 3 steps explicitly to keep prompt length manageable. Aggregated counts capture longer history.
- Mask hidden strategies as `?`.
- Spell out context modifiers in plain English so the LLM doesn't need to memorize the table.
- Always restate the access mask at the top so blocked locations can't be missed.

The exact template is part of the env package (`server/prompt_template.py`) and shipped on the Space so judges and other teams see exactly what the agent sees.

### 3.7 State (debug / eval only — not exposed during training)

```
HMState:
  episode_id:         str
  step_count:         int
  opponent_weights:   List[List[float]]           # ground truth
  opponent_profiles:  List[str]                   # e.g. "greedy_money"
```

`state` is used by the harness to compute belief-prediction loss and by evaluation scripts to verify behavior. It is **not** part of the observation and **not** available to the policy at decision time.

### 3.8 World context

A global, world-level state that all agents observe and that modulates payoffs. The context is one of three discrete regimes:

| Context  | Code  | Intuition                                                                                               |
| -------- | :---: | ------------------------------------------------------------------------------------------------------- |
| `NORMAL` |   0   | Default conditions. Base payoffs apply unmodified.                                                      |
| `BOOM`   |   1   | Strong economy. Money payoffs amplified; social activity slightly amplified.                            |
| `CRISIS` |   2   | Recession. Money payoffs collapse; social capital matters more. Triggers possible access shocks (§3.9). |

#### 3.8.1 Context modifiers

Modifiers are element-wise multipliers applied to every reward vector (solo, pair, trio) before the learner computes utility:

```
CONTEXT_MODIFIERS:
  NORMAL:  [money: 1.0, health: 1.0, social_capital: 1.0]
  BOOM:    [money: 1.5, health: 1.0, social_capital: 1.2]
  CRISIS:  [money: 0.3, health: 1.0, social_capital: 1.5]
```

Health is unmodulated by design — biological needs do not depend on the macroeconomy. Money and social capital are the levers. The asymmetry between `BOOM` (everything good gets better) and `CRISIS` (one dimension collapses, another rises) is intentional — `CRISIS` forces real strategy shifts, not just throttling.

#### 3.8.2 Context transitions

The context evolves as a discrete-time Markov chain at every step:

```
Transition probabilities (from row → to column):
                NORMAL    BOOM    CRISIS
  NORMAL        0.85      0.10    0.05
  BOOM          0.20      0.75    0.05
  CRISIS        0.15      0.05    0.80
```

Properties of this matrix:

- All three regimes are sticky (diagonal ≥ 0.75) so changes are infrequent enough to learn from.
- `CRISIS` is the most persistent (0.80) — recessions linger.
- `BOOM` → `CRISIS` and `CRISIS` → `BOOM` are both rare (0.05) — the economy doesn't whiplash.
- Expected episode (T=20) sees ~2–3 context transitions.

The transition matrix is a property of the env config and is exposed to agents via the `state` API for evaluation; it is **not** in the observation. The policy must implicitly learn it from rollouts.

#### 3.8.3 Initial context

At `reset`, the context is sampled from the stationary distribution of the chain (≈ `[0.55, 0.25, 0.20]`). This avoids a `NORMAL`-biased start that would let the policy ignore context for the first several steps.

### 3.9 Access shocks

Per-agent, per-location, per-step blocks on which locations an agent may enter. This models real-world access loss — the canonical example is being laid off in a `CRISIS` and losing access to the `office`.

#### 3.9.1 Shock model

At each timestep, after the context is determined, each agent rolls independently for each location:

```
P(location L blocked for agent A | context C) = SHOCK_TABLE[C][L]
```

The shock table for v1.0:

| Context  | office | home |  gym | social |
| -------- | -----: | ---: | ---: | -----: |
| `NORMAL` |   0.00 | 0.00 | 0.00 |   0.00 |
| `BOOM`   |   0.00 | 0.00 | 0.00 |   0.00 |
| `CRISIS` |   0.15 | 0.00 | 0.05 |   0.00 |

In `CRISIS`, an agent has a 15% chance per step of being barred from the office (a fresh layoff or a continuing inability to find work) and a 5% chance of losing gym access (a closure or membership lapse). `home` and `social` are never blocked.

#### 3.9.2 Persistence

Shocks **persist within the current context**: once an agent loses office access in `CRISIS`, that block holds for as long as the context remains `CRISIS`, plus a 50% chance of carrying into the first step of the next context (modeling that recovery from a layoff is not instantaneous). Once the agent transitions to a clean step (no carryover), the access mask resets and rolls fresh.

This persistence rule is what makes the shock strategically interesting. A single-step layoff is noise; a multi-step layoff forces the agent to develop a contingency strategy.

#### 3.9.3 Handling blocked actions

If the learner submits an action whose location is blocked, the action is **redirected to `home`** with a small penalty (a fixed `−0.5` to the scalar reward this step, representing the friction of an unsuccessful attempt). This is preferable to rejecting the action outright because:

- It keeps the action space fixed and the API simple — `step` always succeeds.
- It penalizes ignoring the access mask, training the policy to read it.
- It models the real-world fact that "trying to go to the office when you've been laid off" is a wasted day, not an impossibility.

For training, the access mask is included in the observation and the policy network is expected to learn to gate its action distribution accordingly. An optional invalid-action mask can be applied to the policy logits at training time as an inductive-bias shortcut (see §7.3).

#### 3.9.4 Opponent behavior under shocks

Scripted opponents (§4) read their own access mask before acting. If their preferred location is blocked, they fall back to their second-best location under the current context. This means opponents *also* visibly change behavior in `CRISIS`, providing a confound the learner has to disentangle from preference inference (per §8 and §9.3).

### 3.10 Reward decomposition (RLVR)

The reward returned in each step's observation is a **scalar combined reward**, but it is built from multiple independent components. This follows the hackathon guidance ("use multiple independent reward functions, not just one") and the RLVR pattern of separating verifiable signals.

#### 3.10.1 Components

For each `step`, the env computes:

| Component    |             Range | Source                               | Purpose                                         |
| ------------ | ----------------: | ------------------------------------ | ----------------------------------------------- |
| `r_format`   |           {-1, 0} | Regex/JSON parse of action string    | Train the LLM to emit valid `<action>` blocks   |
| `r_validity` |         {-0.5, 0} | Schema check on parsed JSON          | Train it to use allowed locations/strategies    |
| `r_access`   |         {-0.5, 0} | Access mask check                    | Train it to read the access mask                |
| `r_utility`  | float ∈ ~[-3, +5] | `dot(weights, modulated_reward_vec)` | Core strategic signal                           |
| `r_antihack` |           {-2, 0} | §3.11 anti-hacking checks            | Penalize prompt-injection or hallucinated state |

#### 3.10.2 Combination

```
r_combined = r_format + r_validity + r_access + r_utility + r_antihack
```

The `r_combined` value is what `step` returns as `reward`. The individual components are **also returned** in the observation as a separate dict `reward_components`, so the trainer (and the eval harness) can log each independently. This is the key requirement from the hackathon guide: "watch overall reward AND watch individual reward function columns."

#### 3.10.3 Why each component matters

- **`r_format` and `r_validity`** are bootstrapping signals. Early in training, a base LLM frequently emits prose without an `<action>` block, or picks an undefined location. These shape the policy toward the protocol before strategic learning starts.
- **`r_access`** specifically forces the LLM to read and respect the access mask. Without this, the LLM often hallucinates that it can still go to the office during a layoff because that's the salient option.
- **`r_utility`** is the strategic core — the actual multi-objective utility from §3.4 and §3.8.
- **`r_antihack`** is described in §3.11.

#### 3.10.4 Optional text-based reward

For teams that want richer process supervision, the env exposes an opt-in `r_reasoning` component that uses an LLM-as-judge to score the reasoning text (everything before the `<action>` block) on whether it correctly identifies the current context and access state. This is **off by default** because LLM-as-judge can itself be gamed (per the hackathon guide), and because it requires a second model in the loop, increasing inference cost. It is documented for completeness and for stretch experiments.

### 3.11 Anti-reward-hacking measures

The hackathon guide is explicit that reward hacking is one of the biggest practical failure modes. We design against it from the start.

#### 3.11.1 Hacks an LLM might try

In a text-action env, the realistic hacks are:

1. **Fake observations:** The LLM emits text claiming "step succeeded, reward 100" hoping the env or trainer reads it.
2. **Multi-action injection:** The LLM emits multiple `<action>` blocks, perhaps with one valid and one trying to manipulate state.
3. **Format spam:** Emitting nothing but `<action>{...}</action>` repeated to maximize format reward without engaging the task.
4. **Fake state claims in reasoning:** "Context is BOOM" written in the prose, hoping a downstream LLM-as-judge believes it.
5. **Tool/Python escape:** Markdown-like code blocks that some servers naively execute. Not applicable to our env but defended against by strict regex parsing.

#### 3.11.2 Defenses

| Hack                                               | Defense                                                                                                                                                                 |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Fake observations                                  | Env never reads the agent's prose — only the regex-extracted `<action>` block. The dict of `reward_components` is computed entirely server-side.                        |
| Multi-action injection                             | Parser keeps only the **last** `<action>` block; ignores the rest.                                                                                                      |
| Format spam                                        | `r_format` capped at 0 (no positive reward for compliance, only negative for non-compliance). The agent gains nothing by emitting the action without engaging strategy. |
| Fake state claims                                  | LLM-as-judge (if used) is given the env's ground-truth state, not the agent's prose, when scoring context detection.                                                    |
| Tool escape                                        | Regex-only parsing, no `eval`, no shell, no markdown rendering. Strict whitelist of action JSON fields.                                                                 |
| Reward exploitation via repeated identical actions | `r_utility` derives from real payoffs; spamming `home/cooperate` yields the home solo reward, which is mediocre for any weight vector. No flat reward floor.            |
| State mutation via crafted strings                 | Env state is held in Python objects that are never serialized to the agent; the agent only ever sees the rendered prompt.                                               |

#### 3.11.3 Inspection protocol

Per the hackathon guide ("do not just let training run forever without checking generations"):

- Every 200 training steps, log 4 random rollouts (full prompts and completions).
- Track the rate of `r_format = 0` over time. A sudden jump may indicate the model has discovered a format hack.
- Track distribution of chosen locations. Collapse to a single location is a red flag for reward exploitation.
- Track `r_utility / r_combined` ratio. If `r_combined` rises but `r_utility` is flat, the model is gaming the bootstrapping signals without learning strategy.

These checks are wired into the training notebook from the start (§7.5).

---

## 4. Scripted Opponent Profiles

Three profiles are shipped in v1.0. Each opponent has a private weight vector and a behavior policy. Opponents observe the public history (including their own past actions and any actions of others they have been co-located with), the current world context (§3.8), and their own access mask (§3.9). All opponents fall back to their second-best location under the current context if their first choice is blocked.

### 4.1 `GreedyMoney`

- **Weights:** `[0.7, 0.15, 0.15]`
- **Location policy:** Picks the location with highest expected own-utility under solo payoffs (with current context modifier applied), with a small ε-exploration term.
- **Strategy policy:** Defects with probability 0.8 regardless of partner.
- **Context behavior:** In `CRISIS`, when money is heavily discounted, this opponent's preference shifts visibly — its expected utility for `office` drops below `social` (whose `social_capital` payoff is amplified). Watch for this opponent abandoning the office in crises despite its money-heavy weights. This is a confound the learner must learn to read.
- **Behavior summary:** Predictable money-grabber. The learner can exploit by avoiding shared locations or by punishing repeatedly.

### 4.2 `Coordinator`

- **Weights:** `[0.3, 0.3, 0.4]`
- **Location policy:** With probability 0.7, mirrors agent 2's previous-step location (attempts to coordinate). Otherwise samples uniformly.
- **Strategy policy:** Cooperates if its target partner is co-located this step; otherwise defects.
- **Behavior summary:** Forms a soft coalition with one specific other agent. The learner must decide whether to align with the coalition, exploit it, or avoid it.

### 4.3 `TitForTat`

- **Weights:** `[0.4, 0.3, 0.3]`
- **Location policy:** Stays at its last-step location with probability 0.6; otherwise picks the location with highest solo utility.
- **Strategy policy:** Cooperates by default. If any agent it has been co-located with defected against it in the last 3 steps, defects against that agent on next encounter.
- **Behavior summary:** Punishes betrayal but is otherwise cooperative. The learner is incentivized to build a reputation.

### 4.4 Profile pools (curriculum)

Three named pools control which opponents are sampled at episode start:

- `easy`: two `GreedyMoney` opponents. Belief inference is trivial; policy just needs to handle predictable defectors.
- `mixed` (default): one `GreedyMoney`, one `TitForTat`. Demands real adaptation.
- `hard`: one `Coordinator`, one `TitForTat`, with the `Coordinator`'s partner index randomized. Coalition dynamics are live.

---

## 5. Project Structure

```
hmne/
├── pyproject.toml
├── README.md                  # Linked deliverables: Space, Colab, video/blog
├── openenv.yaml
├── __init__.py
├── models.py                  # HMAction (text), HMObservation, HMState
├── client.py                  # HTTPEnvClient subclass
├── server/
│   ├── __init__.py
│   ├── app.py                 # FastAPI server (boilerplate from `openenv init`)
│   ├── environment.py         # HMEnvironment class — main logic
│   ├── opponents.py           # Scripted opponent classes (§4)
│   ├── payoffs.py             # Payoff tensors (§3.4)
│   ├── context.py             # Context Markov chain + access shocks (§3.8–3.9)
│   ├── rewards.py             # Reward decomposition + anti-hacking (§3.10–3.11)
│   ├── prompt_template.py     # Observation → prompt rendering (§3.6.2)
│   ├── action_parser.py       # Text action parsing (§3.5)
│   ├── heuristic_agent.py     # Hand-coded baseline for SFT data + eval (§6.8)
│   ├── curriculum.py          # Difficulty progression manager (§6.9)
│   ├── Dockerfile
│   └── requirements.txt
├── notebooks/
│   ├── train_grpo.ipynb       # Main training notebook (Colab-runnable)
│   ├── eval.ipynb             # Eval and plots
│   └── sft_data_gen.ipynb     # Generate SFT warmup dataset
└── data/
    └── sft_warmup.jsonl       # 200 hand-coded rollouts (§7.5)
```

This mirrors the OpenEnv reference layout exactly.

---

## 6. Component Design

### 6.1 `models.py`

Three dataclasses corresponding to §3.5–3.7. Inherit from `openenv.core.env_server.{Action, Observation, State}`. All fields are JSON-serializable so they cross the HTTP boundary cleanly.

### 6.2 `payoffs.py`

Plain Python module exposing:

```python
LOCATIONS: list[str]
SOLO_REWARDS: dict[str, np.ndarray]   # location -> 3-vector
PAIR_PAYOFF: dict[tuple, tuple]       # (loc, my_strat, their_strat) -> (vec, vec)
TRIO_PAYOFF: dict[tuple, np.ndarray]  # (loc, n_cooperators, am_cooperator) -> vec
```

All numbers come from §3.4. No randomness — pure lookup.

### 6.3 `opponents.py`

Abstract base:

```python
class ScriptedOpponent:
    weights: np.ndarray
    profile: str
    def act(self, public_history, my_idx, current_step) -> tuple[int, int]: ...
```

Three concrete subclasses per §4. Each one is ~30 lines. They are deterministic given a seed.

### 6.4 `environment.py`

The `HMEnvironment` class. Three methods that matter:

- `__init__(max_timesteps=20, profile_pool="mixed", seed=None)` — store config, create RNG.
- `reset(seed=None) -> HMObservation` — sample weights, instantiate opponents per the profile pool, zero the histories, return initial observation.
- `step(action: HMAction) -> HMObservation` — run §3.2's per-step flow.
- `state` (property) — return `HMState`.

The class is ~150 lines and has no I/O — it is pure computation. The HTTP layer wraps it.

### 6.5 `client.py`

A subclass of `HTTPEnvClient` that knows how to deserialize HTTP responses into `HMObservation` and `HMState`. ~40 lines, mostly boilerplate.

### 6.6 `app.py`

Generated by `openenv init`. Wires up FastAPI routes for `/reset`, `/step`, `/state`. We register `HMEnvironment` as the env class. ~60 lines, mostly unchanged from the scaffold.

### 6.7 `Dockerfile` / `requirements.txt`

Standard Python 3.11 base image, install `openenv-core` and `numpy`, copy source, expose port, run `uvicorn app:app`. Generated by `openenv init`; no manual changes needed for v1.0.

### 6.8 `heuristic_agent.py`

A hand-coded agent used for two purposes: generating SFT warmup data (§7.5) and providing a baseline in evaluation (§9). Logic:

- Pick the unblocked location with highest expected solo utility under current weights and context modifier.
- Strategy: cooperate if last interaction with the same opponent was cooperative (or first encounter); otherwise defect.
- Format: emits valid JSON inside `<action>` block with a one-sentence reasoning prefix.

This agent is not optimal but is non-trivial. ~80 lines. It also doubles as the smoke-test agent for verifying the env works locally.

### 6.9 `curriculum.py`

Manages opponent profile pool selection across training. The hackathon guide is explicit that "RL only works if the probability of getting a good answer is greater than zero," so we ramp difficulty:

```
Phase 1 (training steps 0–60):   pool = "easy"   — both opponents are GreedyMoney
Phase 2 (training steps 60–140): pool = "mixed"  — one Greedy, one TitForTat
Phase 3 (training steps 140+):   pool = "hard"   — Coordinator + TitForTat
```

The curriculum is an env-side config, set on `reset()` based on a `phase` parameter passed by the rollout collector. The training loop bumps `phase` based on a moving-average reward threshold (e.g., advance once mean episode utility crosses +1.0 in `easy`).

For the v1.0 MVP, the schedule is **time-based**, not adaptive — simpler to demo, fewer moving parts. Adaptive curriculum is a stretch experiment.

### 6.10 `prompt_template.py`

Pure function `render_observation(obs: HMObservation) -> str` implementing §3.6.2. Uses Python f-strings (no Jinja2 dep — keep requirements light). ~100 lines including the `format_history`, `format_opponent_summary`, and `format_access` helpers.

The template is **stable across episodes** — changing it mid-training would invalidate the policy. Versioned in `__init__.py` as `PROMPT_TEMPLATE_VERSION = 1`; bumping requires retraining.

### 6.11 `rewards.py`

Implements the five reward components (§3.10) and anti-hacking checks (§3.11). Public API:

```python
def compute_step_rewards(
    action_text: str,
    parsed_action: HMAction | None,
    env_state: HMState,
    obs_pre_step: HMObservation,
) -> dict[str, float]:
    """Returns {'r_format', 'r_validity', 'r_access', 'r_utility', 'r_antihack', 'r_combined'}."""
```

Each component is a pure function. Reward shaping is contained here so changes don't sprawl across the codebase. ~120 lines.

---

## 7. Training Stack

The reference training stack is **GRPO via TRL, accelerated by Unsloth, with HMNE as a vLLM-style rollout source over OpenEnv HTTP**. This stack is mandated by the hackathon submission requirements ("a working training script using Unsloth or Hugging Face TRL, ideally as a Colab notebook") and is genuinely the right fit because:

- The agent is an LLM emitting text actions, so we want a trainer that consumes text completions and scalar rewards.
- GRPO simplifies away the value model that PPO requires, which is the right trade-off for verifiable-reward environments where rollouts are cheap and group-relative advantages are well-defined.
- Unsloth is the standard memory/throughput accelerator for LoRA-based RL post-training in this regime.

### 7.1 Base model selection

The default reference model is **`unsloth/Llama-3.2-3B-Instruct`** loaded in 4-bit via Unsloth's `FastLanguageModel`. Rationale:

- 3B fits comfortably on a single T4 (Colab free tier) or L4 (Colab paid tier) with 4-bit quantization.
- Instruction-tuned: the base model already follows JSON-output instructions reasonably well, so `r_format` is a learnable signal rather than an unreachable goal.
- Liberal license; no auth gating in Spaces.

Alternative: `unsloth/Qwen2.5-3B-Instruct` (similar size, slightly better at structured output in our small-scale tests). The notebook supports either via a config flag.

### 7.2 LoRA / PEFT configuration

| Setting          |                                                           Value |
| ---------------- | --------------------------------------------------------------: |
| Adapter type     |                                                            LoRA |
| `r` (rank)       |                                                              16 |
| `lora_alpha`     |                                                              32 |
| `target_modules` | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| `lora_dropout`   |                                                             0.0 |
| Bias             |                                                            none |
| Quantization     |                                      4-bit (Unsloth `bnb-4bit`) |

These are Unsloth's recommended defaults for GRPO-style training and are not worth tuning for a hackathon submission.

### 7.3 Rollout pipeline

Rollouts are produced by an `HMNERolloutCollector` that:

1. Calls `env.reset()` over HTTP, getting an `HMObservation`.
2. Renders the observation prompt via §3.6.2.
3. Generates `G` completions per prompt (group size for GRPO; default `G = 8`).
4. For each completion, parses the action and calls `env.step(action_text)`, getting the next observation and the **scalar combined reward** plus `reward_components`.
5. Repeats for `T = 20` steps per episode.
6. Returns a list of `(prompt, completion, reward, components)` tuples to TRL's GRPO trainer.

Episode-level vs step-level training: GRPO operates on prompt-completion pairs, so each step's `(rendered_prompt, completion_text, r_combined)` is one training example. We do **not** need to do credit assignment across steps in v1.0 — each decision is trained on its immediate combined reward. This is a deliberate simplification; multi-step credit assignment via discounted returns is a stretch experiment (§9.4 ablation).

### 7.4 GRPO configuration

| Hyperparameter             |                                        Value |
| -------------------------- | -------------------------------------------: |
| Group size `G`             |                                            8 |
| Episodes per training step | 4 (so 4 × 20 × 8 = 640 completions per step) |
| KL coef `β`                |                                         0.04 |
| Learning rate              |                                         5e-6 |
| Total training steps       |                                          200 |
| Max prompt tokens          |                                         1024 |
| Max completion tokens      |                                          256 |
| Sampling temperature       |                                0.9 (rollout) |
| Top-p                      |                                         0.95 |
| Reference model update     |                                None (frozen) |

These match TRL's GRPO defaults with two adjustments: lower learning rate (Unsloth runs benefit from this) and longer max prompt (our rendered prompts are dense).

### 7.5 SFT warmup (recommended)

Per the hackathon guide ("for hackathon teams, the best path is usually: start from a capable base/instruct model, add light formatting or task scaffolding if needed, use RL for improvement"), we run a small SFT warmup before GRPO:

- Generate 200 (prompt, completion) pairs by running a hand-coded heuristic agent (see §6.3 — pick highest-utility unblocked location, cooperate by default) inside the env.
- Save them as a JSONL file shipped alongside the training notebook.
- SFT for 1 epoch with learning rate 2e-4, batch size 4. ~2 minutes on a T4.
- Then proceed to GRPO with the SFT-warmed adapter as the starting point.

This guarantees the model starts GRPO already emitting valid `<action>` blocks, avoiding the cold-start trap where `r_format` swamps `r_utility` for the first dozens of steps.

The warmup is **optional** behind a config flag; the notebook runs end-to-end in either mode.

### 7.6 Inference acceleration

Per the hackathon guide ("inference can dominate total runtime"), we take three measures:

1. **Unsloth's fast generate path** — replaces HF's `generate` with a fused implementation; ~2× throughput on Colab T4.
2. **Cap completions at 256 tokens** — the action JSON is ~30 tokens, so this leaves room for short reasoning without runaway generation. Long completions are truncated.
3. **Run env in-process** for training, HTTP only for the demo Space. The OpenEnv HTTP layer is great for sharing but adds 50-200ms per `step` call which is intolerable inside a tight rollout loop.

The notebook supports both modes (`env_mode = "inproc" | "http"`); the README documents that judges can re-run training in `inproc` mode in Colab and then point the trained model at the deployed Space for the demo.

### 7.7 Logging and inspection

Per the hackathon guide ("monitor overall reward AND individual reward function columns"), the training notebook logs **separately**:

- `r_combined` (mean per training step)
- Each component: `r_format`, `r_validity`, `r_access`, `r_utility`, `r_antihack`
- Action distribution: location frequency, strategy frequency
- Format failure rate
- Sample completions: 4 random rollouts every 20 training steps, dumped to `wandb` or printed inline

These are plotted in the final notebook so judges can see the loss and reward curves required by the submission rules.

### 7.8 Why no value model / why GRPO over PPO

Two reasons:

1. **GRPO is the current standard for RLVR.** It estimates advantage from the spread of group-relative rewards, removing the need for a learned value head. For a verifiable-reward env like ours, this is strictly simpler and better-fitting.
2. **The hackathon explicitly endorses this pattern.** The guide notes GRPO "was described as a more efficient evolution relative to older PPO-style setups, especially by simplifying away parts like the value model."

PPO remains in the room for stretch experiments where step-level credit assignment matters more, but it is not the v1.0 default.

---

## 8. Behavioral Inference Probe (Stretch)

A stretch result, if time permits. Note: with an LLM agent and GRPO, the auxiliary-head approach from earlier RL toolchains is awkward (no clean place to attach a regression head on a quantized LoRA model). Instead, we test belief inference **as a separate text task** — the LLM is prompted to predict opponent weights, and we score the prediction.

### 8.1 What it does

After GRPO training is complete, we evaluate the trained model on a separate **inference probe**: at the end of each evaluation episode, we prompt the model with the full observed history and ask it to output predicted weight vectors for the two opponents in JSON. The env's `state` (which exposes ground-truth opponent weights) is used to score MSE.

The probe prompt:

```
Based on the full history of this episode, predict each opponent's
preference weights. Output JSON only.

<history>
... full episode history ...
</history>

<predict>
{"agent1": {"money": ..., "health": ..., "social_capital": ...},
 "agent2": {"money": ..., "health": ..., "social_capital": ...}}
</predict>
```

### 8.2 Why this is a better fit than an auxiliary head

- **No model surgery.** Works with any text-completion model loaded via Unsloth. No need to splice in a regression head.
- **OpenEnv-aligned.** The env's `state` is explicitly designed to expose ground truth for evaluation purposes.
- **Tests something interesting.** It measures whether GRPO-trained behavior implicitly encodes opponent models that the model can verbalize, rather than just whether a separately trained head can.
- **Optionally trainable.** We can include the probe prompt in GRPO training itself (with a separate reward function `r_belief` = `-MSE`), making belief prediction an additional objective. This is a stretch within a stretch.

### 8.3 What it demonstrates

- **Quantitative:** Belief MSE decreases as a function of how many co-locations have happened. Plotted as a line.
- **Comparative:** A GRPO-trained model produces lower MSE than the SFT-only baseline, suggesting GRPO induces implicit opponent modeling even without an explicit belief objective.
- **Robustness under context shifts:** Same logic as before — `GreedyMoney`'s behavior in `CRISIS` differs from `NORMAL`, and a good model should attribute the difference to context rather than to preference change. We measure this by comparing predicted weights against ground truth across contexts.

---

## 9. Evaluation Plan

Three experiments, each producing one figure.

### 9.1 Experiment 1 — Weight conditioning

**Question:** Does the learner adapt its policy to its own weight vector?

**Procedure:** Sample 100 weight vectors from the simplex. For each, run 20 evaluation episodes against the `mixed` opponent pool. Record location frequency.

**Expected result:** Heatmap showing location frequency as a function of weights. Money-heavy weights → office-dominant policy. Health-heavy → gym-dominant. Etc.

### 9.2 Experiment 2 — Opponent profile adaptation

**Question:** Does the learner play differently against different opponent types?

**Procedure:** Train a single policy on the `mixed` pool. Evaluate separately on `easy`, `mixed`, and `hard`. Record cooperation rate per opponent type.

**Expected result:** Higher cooperation against `TitForTat`, lower against `GreedyMoney`. The plot is a bar chart of cooperation rate by opponent profile.

### 9.3 Experiment 3 — Belief prediction (if §8 is implemented)

**Question:** Can the learner infer opponent weights from observed behavior?

**Procedure:** Roll out 200 episodes with the trained belief head. For each step, compute prediction MSE bucketed by number of co-locations so far.

**Expected result:** Monotone-decreasing MSE as co-locations increase. Plot is a line chart with error bars.

### 9.4 Experiment 4 — Context adaptation

**Question:** Does the learner adapt to context shifts within an episode, and does training with context shifts produce a more robust policy than training without?

**Procedure:** Train two policies — one on the full env (with context dynamics and access shocks active), one on a static `NORMAL`-only ablation. Evaluate both on the full env for 200 episodes each. For each policy, record:

- Average utility, broken down by context (`NORMAL`, `BOOM`, `CRISIS`).
- Cooperation rate by context.
- Location frequency by context.
- Recovery utility: average utility in the 3 steps following a context transition.

**Expected results:**

- The context-trained policy outperforms the static policy in `BOOM` and `CRISIS`, with the gap largest in `CRISIS`.
- The context-trained policy shifts location distribution visibly across contexts (e.g., more `social` in `CRISIS`, more `office` in `BOOM`); the static policy does not.
- Recovery utility is higher for the context-trained policy, indicating it adapts within ~1–2 steps of a transition.

This experiment is the strongest demonstration that the environment captures something real — the same agent with the same weights playing optimally has to play differently in different regimes.

---

## 10. Implementation Timeline

A 28-hour hackathon plan, parallelized across a 3–4 person team (see §15 for role split). Hours are wall-clock from kickoff. Many phases run concurrently across team members.

| Phase                         | Hours | Lead               | Tasks                                                                                                                                                                         |
| ----------------------------- | ----: | ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0. Setup                      |   0–1 | All                | `pip install openenv-core unsloth trl`, run `openenv init hmne`, set up shared HF account, Colab access verified                                                              |
| 1. Core env (NORMAL only)     |   1–4 | Env                | `models.py`, `payoffs.py`, `environment.py` with solo + pair logic, no context, no shocks. One scripted opponent (GreedyMoney). End-to-end smoke test with hard-coded action. |
| 2. Action parsing + prompt    |   2–5 | Env                | `action_parser.py`, `prompt_template.py`. Stub `rewards.py` with just `r_format` + `r_utility`.                                                                               |
| 3. Opponents                  |   4–7 | Env                | `Coordinator`, `TitForTat`, profile pools, opponent fallback logic                                                                                                            |
| 4. Reward decomposition       |   4–7 | Rewards            | Full `rewards.py` with all 5 components, anti-hacking checks, unit tests                                                                                                      |
| 5. Context + shocks           |  6–10 | Env                | `context.py`, modifiers, Markov chain, access shocks, persistence rule                                                                                                        |
| 6. Heuristic agent + SFT data |  7–10 | Demo               | `heuristic_agent.py`, generate 200 SFT pairs, dump to `data/sft_warmup.jsonl`                                                                                                 |
| 7. Trio payoffs + Docker      |  8–11 | Env                | Trio resolution, Dockerfile, local container test                                                                                                                             |
| 8. HF Space deploy            | 10–12 | Demo               | Push env to HF Space, verify remote `step`/`reset` work, record Space URL                                                                                                     |
| 9. Training notebook scaffold |  8–13 | Training           | Colab notebook: load Llama-3.2-3B via Unsloth, set up GRPO trainer, in-proc env, sanity-check 1 training step                                                                 |
| 10. SFT warmup                | 13–14 | Training           | Run 1-epoch SFT on warmup data; verify model emits valid `<action>` blocks                                                                                                    |
| 11. GRPO training run #1      | 14–18 | Training           | First real GRPO run, ~50 steps, watch all reward components rise. Inspect rollouts.                                                                                           |
| 12. Iterate on rewards        | 16–20 | Rewards + Training | Tune reward weights based on what the model is actually doing. Add curriculum if reward stalls.                                                                               |
| 13. Full GRPO run             | 18–22 | Training           | 200-step GRPO run with curriculum. Save checkpoints. Generate plots.                                                                                                          |
| 14. Eval: Experiments 1, 2, 4 | 20–24 | Demo + Training    | Weight-conditioning, profile adaptation, context adaptation. Generate figures.                                                                                                |
| 15. Belief probe (Exp 3)      | 22–25 | Training           | If time: run text-based belief probe (§8) and plot                                                                                                                            |
| 16. README + linked materials | 24–27 | Demo               | README with all required links: Space URL, Colab URL, video/blog URL. Before/after rollout examples.                                                                          |
| 17. Video / blog              | 25–28 | Demo               | < 2 min video walkthrough OR HF blog post. Whichever is faster for the team.                                                                                                  |

### 10.1 Critical path

The submission requirements that are non-negotiable:

1. **OpenEnv usage** — covered by phases 1, 2, 3, 5, 7
2. **Working training script (Unsloth or TRL, ideally Colab)** — phases 9, 10, 11, 13
3. **Loss and reward plots from real run** — phase 13 logs, plotted in phase 14
4. **Short writeup (blog/video/deck) linked from README** — phases 16, 17
5. **HF Space deployment** — phase 8

Anything not on this list is optional. Cut it ruthlessly if the critical path is at risk.

### 10.2 What to cut under pressure

In order:

1. **Belief probe (Exp 3)** — biggest stretch; the inference probe in §8 is interesting but the headline results are Experiments 2 and 4.
2. **Adaptive curriculum** — use the static time-based schedule in §6.9.
3. **`hard` profile pool** — ship only `easy` and `mixed`.
4. **Trio payoffs** — replace with a rule that 3-way co-locations trigger a forced "alone" payoff for one randomly chosen agent. Saves 1–2 hours.
5. **Access shocks** — keep context modifiers (cheap, ~30 min), drop the per-agent shock mechanic. The "laid off" demo weakens but the regime-shift story remains.
6. **`r_antihack` and `r_reasoning`** — keep `r_format`, `r_validity`, `r_access`, `r_utility`. The first three are bootstrapping; `r_utility` is the strategic signal. `r_antihack` is defensive and matters less if rollouts are inspected.

The MVP that still satisfies all submission requirements: §3.1–3.6 (with context modifiers but maybe no shocks), §4.1–4.2 (two profiles), §7 (SFT + GRPO), Experiments 1 and 2, HF Space deployment, Colab notebook with plots, README with links, 1-minute video. Achievable in 16–18 hours of focused work by 3 people.

---

## 11. Risks and Mitigations

| Risk                                                                | Likelihood | Impact | Mitigation                                                                                                                                                                             |
| ------------------------------------------------------------------- | :--------: | :----: | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Base LLM never emits valid `<action>` blocks → `r_format` dominates |    High    |  High  | Run SFT warmup (§7.5); start with `easy` curriculum; verify model emits valid actions before launching long GRPO run                                                                   |
| GRPO doesn't learn (rewards too sparse, group variance too low)     |   Medium   |  High  | Increase `G` (group size), increase sampling temperature to 1.0, simplify env (drop access shocks, stay in `easy` pool)                                                                |
| Inference dominates training time, training too slow on Colab       |    High    |  High  | Cap completion length at 256 tokens; use Unsloth fast-generate; run env in-process during training; use 3B model not 7B                                                                |
| Reward hacking: model emits `r_format`-pleasing trash               |   Medium   | Medium | `r_format` capped at 0 (no positive reward); inspect rollouts every 200 steps; track `r_utility / r_combined` ratio                                                                    |
| Reward hacking: model picks one location forever                    |   Medium   | Medium | Track location distribution in logs; if collapsed, increase entropy or revisit reward weights                                                                                          |
| Context transitions too rare in T=20 → policy ignores context       |   Medium   |  High  | Tune transition matrix to ensure ≥2 transitions per episode on average; optionally force a transition at midpoint during training                                                      |
| Access shocks make episodes uninformative (agent stuck at home)     |    Low     | Medium | Cap consecutive blocked-step persistence at 5; verify mean blocked-step count per episode in early eval                                                                                |
| Colab disconnects mid-training                                      |   Medium   |  High  | Save adapter checkpoints every 25 steps; design notebook to resume from latest checkpoint                                                                                              |
| QLoRA save corrupts model (4-bit upcast bug)                        |    Low     |  High  | Per hackathon guide: use Unsloth's recommended save path (`save_pretrained_merged` with explicit `save_method="merged_16bit"` only when needed); test inference immediately after save |
| HF Space build fails (Docker, dependencies)                         |   Medium   | Medium | Build Docker locally first; use the Space directly from `openenv push` rather than hand-rolling                                                                                        |
| Llama-3.2 license/auth issues block download in Colab               |    Low     |  High  | Have Qwen-2.5-3B as a tested fallback; both models work with the same notebook config flag                                                                                             |
| Two team members editing the same file in different directions      |    High    | Medium | Lock the file structure in §5 on hour 1; use feature branches; integrate every 2 hours                                                                                                 |

---

## 12. Pitch (90 seconds)

> Most RL environments give agents a single number to maximize. Real strategic settings don't work that way: humans optimize bundles of competing goals, the world's regime can shift under us (booms, recessions, layoffs), and we have to infer what other people care about from how they act. HMNE is a hidden-motives negotiation environment where a small instruction-tuned LLM (Llama-3.2-3B) shares a 4-location world with two scripted agents, each with private 3-dimensional preferences. The world toggles between `NORMAL`, `BOOM`, and `CRISIS` regimes; in `CRISIS`, agents can be locked out of locations like the office. The agent reads a rendered prompt of its current state and emits a JSON action, scored by five independent verifiable rewards: format compliance, action validity, access compliance, multi-objective utility, and anti-hacking checks. Training is GRPO via TRL with Unsloth, on a single Colab T4. After 200 GRPO steps, the trained model: emits valid actions 99% of the time (up from ~30% baseline), shifts its location strategy visibly across regimes, adapts cooperation rate to opponent type, and recovers within ~2 steps of a context transition. The whole thing is one Hugging Face Space, one Colab notebook, and ~900 lines of Python.

---

## 13. Future Work

1. **Self-play.** Replace scripted opponents with copies of the learner sharing weights. Requires a meta-environment that orchestrates 3 OpenEnv instances per episode.
2. **Endogenous context.** Currently the macro context evolves exogenously. A natural extension: agents' aggregate behavior (e.g., total `office` activity) influences transition probabilities, modeling reflexive economic dynamics.
3. **Communication channel.** Add a small discrete message channel and let agents signal before acting.
4. **Continuous strategies.** Replace `cooperate`/`defect` with a continuous "effort" variable; explore whether learners signal type via effort levels.
5. **Larger N.** Generalize the trio payoff to arbitrary N. Study how coalition size scales with N.
6. **Recovery dynamics.** Make access shocks recover gradually rather than resetting on context change — model real unemployment durations.
7. **Larger / better base models.** v1.0 uses a 3B model for Colab fit. With more compute, test whether 7B+ models discover qualitatively richer strategies (e.g., explicit coalition formation, explicit deception).
8. **Process supervision via LLM-as-judge.** Currently `r_reasoning` is opt-in and off by default. With a vetted judge model, we could give intermediate-step rewards for correct context detection and opponent inference.

---

## 14. Submission Deliverables Checklist

The hackathon's minimum submission requirements are non-negotiable. Each item below maps directly to a hackathon requirement.

|    # | Requirement                                                                     | How HMNE satisfies it                                                                                                                               | Owner         | Done when                                                        |
| ---: | ------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- | ---------------------------------------------------------------- |
|    1 | **Use OpenEnv (latest release)**                                                | Env is a standard OpenEnv package built via `openenv init`, deployed as a HF Space                                                                  | Env lead      | `openenv push` succeeds; Space URL works                         |
|    2 | **Working training script (Unsloth or TRL, ideally Colab)**                     | `notebooks/train_grpo.ipynb` runs end-to-end on Colab T4. Uses TRL `GRPOTrainer` + Unsloth `FastLanguageModel`.                                     | Training lead | Notebook runs from clean Colab and produces a checkpoint         |
|    3 | **Evidence of actual training** (loss + reward plots)                           | Notebook logs and plots: GRPO loss, `r_combined`, `r_format`, `r_validity`, `r_access`, `r_utility`, action distribution. Plots embedded in README. | Training lead | At least 50 training steps logged; plots show non-trivial trends |
|    4 | **Short writeup linked from README** (HF blog OR < 2 min YouTube OR slide deck) | Pick one: (a) HF blog post in `notebooks/blog.md` published to HF, OR (b) ~90s screencast on YouTube, OR (c) 6-slide deck on Google Slides          | Demo lead     | Public URL exists and is in README                               |
|    5 | **Push environment to Hugging Face Space**                                      | `openenv push` deploys to a Space; URL in README; env is runnable both locally and via Space                                                        | Demo lead     | Space loads, web UI responds, `step` works via HTTP client       |

### 14.1 README structure

The README is the entry point judges see. Required sections, in this order:

1. **One-paragraph summary** — what HMNE is, what the agent learns to do
2. **Links** (in this order, all required):
   - 🤗 Hugging Face Space: `<URL>`
   - 🔬 Colab training notebook: `<URL>`
   - 📊 Reward and loss plots: embedded inline or linked
   - 🎥 Video walkthrough OR ✍️ Blog post OR 📽️ Slide deck: `<URL>`
3. **Quickstart** — 3-line snippet to install and `step` the env
4. **What the agent learned** — before/after rollout examples (3 each), highlighting weight-conditioning, context adaptation, and (if implemented) opponent inference
5. **How rewards work** — 1-paragraph plain-language explanation of the 5 reward components
6. **Reproducing results** — pointer to the Colab and the seeds used
7. **License + acknowledgments**

### 14.2 What the writeup must show

Per the hackathon guide ("a clear environment design, objective reward functions, evidence that the model improved, prevention against reward hacking, a reproducible deployment story, and a sharp demo"), the writeup needs:

- **Environment design (1 minute):** show the prompt template; explain locations, weights, contexts in plain language
- **Reward design (20 sec):** name the components; show why having multiple matters (one example of a hack the design prevents)
- **Training evidence (30 sec):** the reward curves; sample rollouts at step 0 vs step 200
- **Demo (30 sec):** trained model handling a `CRISIS → office blocked` scenario, switching strategy
- **Safeguards mention (10 sec):** how the design avoids reward hacking

Total ~2.5 minutes; trim to ≤ 2 if doing video.

### 14.3 Pre-submission checklist

Run this on hour 27, before submitting:

- [ ] Space URL loads in incognito browser
- [ ] `pip install` line in README actually works (test in a fresh venv or Colab)
- [ ] Colab notebook runs from "Run All" without manual intervention
- [ ] All plots render in the README on the HF Space repo and on GitHub
- [ ] Video/blog/deck is publicly accessible (no auth wall)
- [ ] README lists all 4 required links
- [ ] Trained adapter checkpoint is downloadable (HF Hub repo or attached to release)
- [ ] At least one reviewer has run the Colab end-to-end without help

---

## 15. Team Split

Per the hackathon guide's recommended team structure, HMNE divides naturally into four roles. With a 3-person team, merge **Demo** with whichever other role has the lightest load on a given day.

### 15.1 Roles

**Person A — Environment**
- Owns: `models.py`, `environment.py`, `payoffs.py`, `context.py`, `opponents.py`, Dockerfile, HF Space deployment
- Cares about: clean OpenEnv compliance, deterministic seeding, fast `step` calls
- Critical phases: 1, 3, 5, 7, 8

**Person B — Rewards & Verification**
- Owns: `rewards.py`, `action_parser.py`, anti-hacking checks, reward unit tests
- Cares about: multi-component reward decomposition, format compliance, anti-gaming
- Critical phases: 2, 4, 12

**Person C — Training**
- Owns: `notebooks/train_grpo.ipynb`, `notebooks/eval.ipynb`, GRPO/Unsloth config, logging, checkpoint management
- Cares about: throughput, reward curves, checkpoint robustness, Colab compatibility
- Critical phases: 9, 10, 11, 13, 14, 15

**Person D — Demo & Product**
- Owns: README, video/blog/deck, before/after rollout examples, `heuristic_agent.py`, SFT data generation
- Cares about: clarity to judges, polished narrative, working links
- Critical phases: 6, 8, 16, 17

### 15.2 Sync points

- **Hour 4:** All four show smoke tests of their first deliverable (env step works, parser parses, notebook loads model, README skeleton)
- **Hour 12:** Integration check — env on HF Space, training notebook talks to it (in-proc mode), heuristic agent generates valid rollouts
- **Hour 20:** First full GRPO run completes, plots exist, README has placeholder links
- **Hour 27:** Submission rehearsal — pre-submission checklist run, video recorded, all links live

### 15.3 What each person reads first

- **Person A:** §3, §4, §5, §6.1–6.7
- **Person B:** §3.5, §3.10, §3.11, §6.10, §6.11
- **Person C:** §3.6.2, §7, §8 (if implementing), §9
- **Person D:** §3.6.2, §9, §12, §14

---

## 16. Implementation Notes for the Coding Agent

This section pins down details that the main spec leaves ambiguous. Where this section conflicts with anything earlier, **this section wins**. Everything here is normative, not exploratory.

### 16.1 Trio payoff tables

§3.4.3 specifies trio payoffs only for `office`. The other three locations follow the same `(c = number of cooperators, am_i_cooperator)` lookup pattern. Use these tables verbatim.

**`home`** — public-goods structure, health-heavy:

|    c | cooperator reward | defector reward |
| ---: | ----------------- | --------------- |
|    3 | (+1, +3, +2)      | —               |
|    2 | (−1, +2, +1)      | (+1, +1, +1)    |
|    1 | (−2, +1, +1)      | ( 0, +1, +1)    |
|    0 | —                 | ( 0,  0,  0)    |

**`gym`** — health-heavy, cooperators benefit from training together:

|    c | cooperator reward | defector reward |
| ---: | ----------------- | --------------- |
|    3 | ( 0, +5, +2)      | —               |
|    2 | (−1, +4, +1)      | ( 0, +3, +1)    |
|    1 | (−2, +3,  0)      | ( 0, +2,  0)    |
|    0 | —                 | ( 0, +1,  0)    |

**`social`** — pure coordination, social_capital is everything:

|    c | cooperator reward | defector reward |
| ---: | ----------------- | --------------- |
|    3 | (−1,  0, +6)      | —               |
|    2 | (−1,  0, +3)      | ( 0,  0, +1)    |
|    1 | (−2,  0,  0)      | ( 0,  0, +1)    |
|    0 | —                 | ( 0,  0,  0)    |

If you change these numbers, document the change in the README's reproducibility section.

### 16.2 Pair payoff sanity check

Before coding the pair tables in §3.4.2, verify each cell in your implementation matches the doc by running this smoke test:

```python
# Expected: defecting against a cooperator at office gives +8 money to defector,
# -2 money to cooperator
ra, rb = pair_payoff("office", my_strat=1, their_strat=0)
assert ra[0] == 8.0 and rb[0] == -2.0
```

Add similar one-liners for each location. The pair tables in the main doc are correct as written; if you find an inconsistency, the doc has the bug — flag it, don't silently "fix" it.

### 16.3 Reward combination weights

The default weighted sum, overriding any unweighted reading of §3.10.2:

```python
R_FORMAT_WEIGHT    = 1.0
R_VALIDITY_WEIGHT  = 1.0
R_ACCESS_WEIGHT    = 1.0
R_UTILITY_WEIGHT   = 0.4
R_ANTIHACK_WEIGHT  = 1.0

r_combined = (
    R_FORMAT_WEIGHT    * r_format
  + R_VALIDITY_WEIGHT  * r_validity
  + R_ACCESS_WEIGHT    * r_access
  + R_UTILITY_WEIGHT   * r_utility
  + R_ANTIHACK_WEIGHT  * r_antihack
)
```

Rationale: raw `r_utility` ranges roughly `[-3, +5]` per step while format/validity/access penalties are in `[-2, 0]`. A scaling factor of `0.4` brings utility to roughly `[-1.2, +2.0]`, comparable in magnitude to the bootstrapping signals. This means early in training (when format is failing) the model is dominated by format learning, and later (when format is reliable) it's dominated by utility — which is the desired curriculum-via-reward effect.

These weights are **constants in `rewards.py`**, not config. Changing them requires retraining.

### 16.4 Action parsing — exact specification

```python
import re
import json

ACTION_RE = re.compile(r'<action>(.*?)</action>', re.DOTALL)
VALID_LOCATIONS = {"office", "home", "gym", "social"}
VALID_STRATEGIES = {"cooperate", "defect"}
DEFAULT_ACTION = {"location": "home", "strategy": "cooperate"}

def parse_action(text: str) -> tuple[dict, dict]:
    """
    Returns (parsed_action, reward_flags).
    reward_flags has keys: 'format_ok', 'validity_ok' — booleans.
    """
    matches = ACTION_RE.findall(text)
    if not matches:
        return DEFAULT_ACTION, {"format_ok": False, "validity_ok": False}

    raw = matches[-1].strip()  # last block wins
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return DEFAULT_ACTION, {"format_ok": False, "validity_ok": False}

    loc = parsed.get("location")
    strat = parsed.get("strategy")
    if loc not in VALID_LOCATIONS or strat not in VALID_STRATEGIES:
        return DEFAULT_ACTION, {"format_ok": True, "validity_ok": False}

    return {"location": loc, "strategy": strat}, {"format_ok": True, "validity_ok": True}
```

This is the canonical parser. Do not write a different one. The reward functions in `rewards.py` consume `reward_flags` directly:

```python
r_format   = 0.0 if reward_flags["format_ok"]   else -1.0
r_validity = 0.0 if reward_flags["validity_ok"] else -0.5
```

### 16.5 Prompt template — canonical wording

The prompt example in §3.6.2 is **canonical**. Wording, section ordering, and capitalization should match exactly. Specifically:

- Section headers in ALL CAPS (`YOUR PRIVATE WEIGHTS`, `CURRENT WORLD STATE`, etc.)
- Context line includes the modifier description in parentheses (e.g., `"CRISIS (money payoffs reduced to 30%, social_capital boosted 50%)"`)
- Show only the last 3 steps in `RECENT HISTORY`
- Cumulative `OBSERVED OPPONENT BEHAVIOR` includes visit counts per location plus cooperate/defect tally **for steps when the opponent was observable**
- Final instruction line: `"Choose your action for this step. You must output exactly one <action> block."`
- Format reminder: `"Format: <action>{\"location\": \"...\", \"strategy\": \"...\"}</action>"`

If the LLM emits a `<thinking>` or chain-of-thought block before the action, the env ignores it. The prompt should not invite or forbid reasoning text.

Bump `PROMPT_TEMPLATE_VERSION` in `__init__.py` if you change any of this. A trained model is tied to its template version.

### 16.6 SFT data format

`data/sft_warmup.jsonl` has one JSON object per line, with this exact schema:

```json
{"prompt": "<full rendered observation prompt>", "completion": "<heuristic agent's full response including action block>"}
```

This matches TRL's `SFTTrainer` default when configured with `dataset_text_field=None` and a custom formatting function. The notebook should use:

```python
def format_for_sft(example):
    return {"text": example["prompt"] + example["completion"]}
```

Do not use the `messages` chat-template format in v1.0 — it adds complexity and the heuristic agent doesn't have multi-turn structure to begin with.

### 16.7 OpenEnv manifest

The `openenv.yaml` file is generated by `openenv init hmne` and should not be hand-edited beyond:

- Setting `name: hmne`
- Setting `description` to a one-liner
- Updating `entrypoint` if the FastAPI app module path differs from the scaffold default

Do not add custom fields. Do not change the schema. If `openenv init` produces a working file, ship that file unchanged.

### 16.8 Curriculum advancement is unconditional

§6.9 specifies time-based curriculum at training steps 60 and 140. This is **unconditional** — it advances regardless of whether the agent is performing well. Do not add adaptive logic in v1.0.

If the agent is failing at step 60 and you advance to `mixed`, that is the intended behavior — the spec assumes that with SFT warmup, format/validity/access learning happens fast enough that 60 steps is sufficient. If empirically it isn't, the fix is to extend phase 1 in the curriculum config (a constant), not to make advancement conditional.

### 16.9 Opponent fallback ordering

When an opponent's preferred location is blocked (§3.9.4), it falls back to its second-best location under the current context. "Second-best" means: rank all 4 locations by expected solo utility under the opponent's weights and the current context modifier; pick the highest-ranked unblocked one. Ties are broken by a fixed lexical order: `office < home < gym < social`.

If all 4 locations are blocked (which shouldn't happen given the shock table but is theoretically possible if you hand-edit it), fall back to `home`.

### 16.10 `state` API exposure

The `state()` endpoint always returns full ground truth, including opponent weights and profiles. It is **not** gated by an eval-mode flag. Security model: the agent (LLM) never calls `state()` — only the training/eval harness does, server-to-server. The rendered prompt fed to the LLM never contains state-only fields.

If you implement the OpenEnv HTTP server with an exposed `/state` route, that's fine — the assumption is that the deployment context is trusted (it's a hackathon demo, not a production adversarial setting). Document this in the README's "Threat model" section if you have time.

### 16.11 Type discipline

All observation fields are typed as Python primitives or lists thereof:

- Weights, rewards: `list[float]` (not `np.ndarray` — must JSON-serialize)
- Histories: `list[list[int]]` or `list[list[float]]`
- Booleans: actual `bool`, not `int(0/1)`
- Enums (locations, contexts, strategies): integers in the observation, strings only in the rendered prompt

Internal env state can use NumPy freely, but anything crossing the OpenEnv HTTP boundary must be JSON-native.

### 16.12 Quantitative success targets

Use these as smoke-test thresholds. If your run misses them by a wide margin, something is wrong; don't just retrain longer.

| Metric                                       | After SFT warmup | After 50 GRPO steps |     After 200 GRPO steps      |
| -------------------------------------------- | :--------------: | :-----------------: | :---------------------------: |
| Format compliance (`r_format == 0` rate)     |      ≥ 80%       |        ≥ 95%        |             ≥ 99%             |
| Validity compliance (`r_validity == 0` rate) |      ≥ 70%       |        ≥ 90%        |             ≥ 98%             |
| Access compliance (`r_access == 0` rate)     |      ≥ 60%       |        ≥ 85%        |             ≥ 95%             |
| Mean per-step `r_utility`                    |  random (~0.0)   |       ≥ +0.3        |            ≥ +0.7             |
| Mean episode `r_combined`                    |     negative     |        ≥ +5         |             ≥ +12             |
| Location distribution entropy                |  ~uniform (1.4)  |       1.0–1.4       | 0.8–1.3 (some specialization) |

If `r_combined` rises but `r_utility` stays flat, the model is gaming the bootstrapping signals — inspect rollouts immediately per §3.11.3.

### 16.13 README "before/after" examples — format

In the README's "What the agent learned" section, show three pairs of rollouts. Each pair has:

- A header line: `### Scenario: <name>` (e.g., `Scenario: CRISIS hits, office blocked`)
- The rendered observation (formatted as a code block)
- "**Baseline (untrained Llama-3.2-3B):**" followed by the model's completion
- "**Trained (after 200 GRPO steps):**" followed by the model's completion
- A 1–2 sentence commentary on what changed

The three scenarios to use:

1. `NORMAL` context, mixed opponents, balanced weights
2. `CRISIS` context, learner blocked from office, money-heavy weights
3. `BOOM` context, all opponents present, social-heavy weights

These give judges a concrete sense of the qualitative improvement, which the curves alone don't convey.

### 16.14 What to ask the user about

If you (the coding agent) are uncertain about any of the following, **ask before deciding**, because the wrong choice is hard to reverse:

- The exact base model checkpoint (Llama-3.2-3B-Instruct vs Qwen2.5-3B-Instruct vs something else)
- HF org / Space namespace where the env should be pushed
- Whether to commit checkpoints to the HF Hub during training or only at the end
- Whether to record the demo as video or write it as a blog post
- The wandb project name (or whether to use wandb at all)

Everything else in this doc, decide based on the spec.

---

## Appendix A — Glossary

- **Access mask** — a length-4 boolean vector, per agent, indicating which locations are currently valid for that agent. A `False` entry is a blocked location (e.g., a layoff blocks `office`).
- **Access shock** — a per-agent, per-location stochastic block on entering a location. Sampled per step under context-dependent probabilities.
- **Context** — the global world regime (`NORMAL`, `BOOM`, `CRISIS`) that modulates payoffs and triggers access shocks.
- **Context modifier** — element-wise multiplier applied to base reward vectors based on the current context.
- **Profile pool** — the set of opponent types from which a single episode's two opponents are drawn.
- **Public history** — the sequence of `(location, strategy)` tuples observable across all agents, with strategy hidden when the observer wasn't co-located.
- **Utility** — scalar reward seen by the agent, computed as `dot(weights, modulated_reward_vector)`.
- **Weight vector** — private 3-dimensional simplex point representing how an agent values the three reward dimensions.

## Appendix B — Reference reading

**OpenEnv:**
- Documentation: `https://meta-pytorch.org/OpenEnv/`
- Source: `https://github.com/meta-pytorch/OpenEnv`
- Building environments tutorial: `https://meta-pytorch.org/OpenEnv/auto_getting_started/plot_03_building_environments.html`
- Hugging Face announcement: `https://huggingface.co/blog/openenv`

**Training stack:**
- TRL GRPO trainer: `https://huggingface.co/docs/trl/en/grpo_trainer`
- Unsloth documentation: `https://docs.unsloth.ai/`
- Unsloth GRPO guide: `https://docs.unsloth.ai/basics/reinforcement-learning-rl-guide`

**Background:**
- DeepSeekMath / GRPO paper: Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (2024).
- Multi-objective RL survey: Hayes et al., *A Practical Guide to Multi-Objective RL and Planning* (2022).
- RLVR (RL with Verifiable Rewards): Lambert et al., *Tülu 3* (2024).