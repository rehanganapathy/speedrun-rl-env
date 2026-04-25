from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from hmne.models import HMAction
from hmne.server.environment import HMEnvironment

STATIC_DIR = Path(__file__).resolve().parent / "static"
PLAY_HTML = STATIC_DIR / "play.html"

app = FastAPI(title="HMNE OpenEnv Server")
env = HMEnvironment()


@app.post("/reset")
def reset(seed: int | None = None):
    return env.reset(seed=seed)


@app.post("/step")
def step(action: HMAction):
    return env.step(action)


@app.get("/state")
def state():
    return env.state


@app.get("/", include_in_schema=False)
def root():
    if PLAY_HTML.exists():
        return FileResponse(PLAY_HTML)
    return JSONResponse(
        {
            "service": "HMNE OpenEnv Server",
            "endpoints": ["/reset", "/step", "/state", "/docs"],
        }
    )


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
