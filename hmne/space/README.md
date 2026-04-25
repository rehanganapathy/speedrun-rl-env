---
title: HMNE
emoji: 🎭
colorFrom: purple
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
license: mit
short_description: Hidden-Motives Negotiation Environment (OpenEnv)
---

# HMNE — Hidden-Motives Negotiation Environment

A multi-objective, multi-agent RL environment built on **OpenEnv**. One learner, two scripted opponents, three private weight dimensions (money, health, social capital), four locations, and a `NORMAL → BOOM → CRISIS` regime that modulates payoffs and triggers per-agent access shocks.

This Space exposes the environment as an HTTP service.

## Endpoints

| Method | Path     | Body / Params                      | Returns          |
| ------ | -------- | ---------------------------------- | ---------------- |
| `POST` | `/reset` | `?seed=<int>` (optional)           | `HMObservation`  |
| `POST` | `/step`  | `{"text": "<action>...</action>"}` | `HMObservation`  |
| `GET`  | `/state` | —                                  | `HMState` (debug) |

`/docs` shows the auto-generated FastAPI schema.

## Quickstart from Python

```python
import requests

URL = "https://YOUR_USERNAME-hmne.hf.space"

obs = requests.post(f"{URL}/reset", params={"seed": 42}).json()
print(obs["rendered_prompt"])

action = '<action>{"location": "office", "strategy": "cooperate", "offer": 2}</action>'
obs = requests.post(f"{URL}/step", json={"text": action}).json()
print(obs["reward"], obs["reward_components"])
```

Or via the typed client:

```python
from hmne.client import HMHTTPClient

client = HMHTTPClient("https://YOUR_USERNAME-hmne.hf.space")
obs = client.reset(seed=42)
obs = client.step('<action>{"location": "gym", "strategy": "cooperate", "offer": 0}</action>')
```

## Action format

```
<action>{"location": "<office|home|gym|social>", "strategy": "<cooperate|defect>", "offer": <int>=0>}</action>
```

The env extracts the **last** `<action>...</action>` block, parses JSON strictly, and applies five verifiable rewards: format, validity, access compliance, multi-objective utility, anti-hacking. See [`DESIGN.md`](https://github.com/YOUR_USERNAME/meta-hf-hackathon/blob/main/DESIGN.md) §3.10 for the full reward decomposition.

## Repository

Source, training notebooks, and design doc:  
**https://github.com/YOUR_USERNAME/meta-hf-hackathon**

## License

MIT.
