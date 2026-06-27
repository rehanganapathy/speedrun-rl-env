from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from hmne.models import HMAction
from hmne.server.environment import HMEnvironment
from hmne.server.heuristic_agent import HeuristicAgent
from hmne.server import model_agent
from hmne.server.prompt_template import render_observation

STATIC_DIR = Path(__file__).resolve().parent / "static"
PLAY_HTML  = STATIC_DIR / "play.html"

app            = FastAPI(title="HMNE OpenEnv Server")
env            = HMEnvironment()
heuristic      = HeuristicAgent()


@app.post("/reset")
def reset(seed: int | None = None):
    return env.reset(seed=seed)


@app.post("/step")
def step(action: HMAction):
    return env.step(action)


@app.post("/auto-step")
def auto_step(
    mode: str = "heuristic",
    x_hf_token: str | None = Header(default=None),
    x_endpoint_url: str | None = Header(default=None),
):
    """Step the environment using a heuristic or the remote GRPO model."""
    if env.step_count >= env.max_timesteps:
        raise HTTPException(status_code=400, detail="Episode is over — call /reset first.")

    current_obs = env._build_observation(0.0, env._zero_reward_components())
    current_obs.rendered_prompt = render_observation(current_obs)

    if mode == "heuristic":
        agent_text = heuristic.choose(current_obs)

    elif mode == "model":
        try:
            agent_text = model_agent.choose(
                current_obs.rendered_prompt,
                token=x_hf_token or "",
                endpoint_url=x_endpoint_url or "",
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    else:
        raise HTTPException(status_code=400, detail=f"Unknown mode '{mode}'. Use 'heuristic' or 'model'.")

    obs = env.step(HMAction(text=agent_text))
    obs.agent_text = agent_text  # type: ignore[attr-defined]
    return obs


@app.get("/model-config")
def model_config():
    """Return inference backend availability."""
    endpoint_set = bool(os.environ.get("HMNE_ENDPOINT_URL", "").strip())
    zero_gpu = False
    try:
        import spaces  # noqa: F401
        zero_gpu = True
    except ImportError:
        pass
    return {
        "model_id":     model_agent.MODEL_ID,
        "zero_gpu":     zero_gpu,
        "endpoint_set": endpoint_set,
        "token_set":    bool(os.environ.get("HF_TOKEN", "").strip()),
    }


@app.get("/state")
def state():
    return env.state


@app.get("/", include_in_schema=False)
def root():
    if PLAY_HTML.exists():
        return FileResponse(PLAY_HTML)
    return JSONResponse({"service": "HMNE OpenEnv Server", "endpoints": ["/reset", "/step", "/state", "/docs"]})


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
