---
title: HMNE
emoji: 🎭
colorFrom: purple
colorTo: indigo
sdk: docker
hardware: zero-gpu
app_port: 8000
pinned: false
license: mit
short_description: Multi-agent RL playground with GRPO model
---

# HMNE — Hidden-Motives Negotiation Environment

A multi-objective, multi-agent RL environment. Play as the learner agent against two scripted opponents, or watch the trained **Qwen3-8B GRPO model** play — powered by **ZeroGPU** (free, no token needed).

## Modes

| Mode | Description |
|------|-------------|
| **You** | Choose location, strategy, offer, and signal each step |
| **Heuristic** | Rule-based utility-maximising agent |
| **Model** | GRPO-trained Qwen3-8B reads the rendered prompt and decides — runs on ZeroGPU |

Model mode uses ZeroGPU shared inference — no HF token or GPU required from you.
First request after idle has a ~30s cold-start while the model loads.

## Optional: custom endpoint

Click **⚙** in the playground to paste your own HF Inference Endpoint URL + token.
When set, that endpoint is used instead of ZeroGPU.

## REST API

| Method | Path | Body / Params | Returns |
|--------|------|---------------|---------|
| `POST` | `/reset` | `?seed=<int>` | `HMObservation` |
| `POST` | `/step` | `{"text": "<action>…</action>"}` | `HMObservation` |
| `POST` | `/auto-step` | `?mode=heuristic\|model` | `HMObservation` + `agent_text` |
| `GET`  | `/model-config` | — | ZeroGPU / endpoint status |
| `GET`  | `/state` | — | `HMState` |

## Quickstart

```python
import requests

URL = "https://Rehangmu1710-hmne.hf.space"
obs = requests.post(f"{URL}/reset", params={"seed": 42}).json()

# Heuristic step
obs = requests.post(f"{URL}/auto-step", params={"mode": "heuristic"}).json()
print(obs["agent_text"])

# Model step (ZeroGPU, ~30s first call)
obs = requests.post(f"{URL}/auto-step", params={"mode": "model"}).json()
print(obs["agent_text"])
```

## License

MIT
