from __future__ import annotations

from dataclasses import asdict

import requests

from hmne.models import HMAction, HMObservation, HMState


class HMHTTPClient:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def reset(self, seed: int | None = None) -> HMObservation:
        resp = requests.post(f"{self.base_url}/reset", params={"seed": seed} if seed is not None else None, timeout=30)
        resp.raise_for_status()
        return HMObservation(**resp.json())

    def step(self, action_text: str) -> HMObservation:
        payload = asdict(HMAction(text=action_text))
        resp = requests.post(f"{self.base_url}/step", json=payload, timeout=30)
        resp.raise_for_status()
        return HMObservation(**resp.json())

    def state(self) -> HMState:
        resp = requests.get(f"{self.base_url}/state", timeout=30)
        resp.raise_for_status()
        return HMState(**resp.json())
