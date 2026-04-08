"""
FastAPI server for the AI Content Detector OpenEnv environment.

Mounts one sub-app per modality × difficulty:
    Text  : /easy  /medium  /hard
    Image : /image/easy  /image/medium  /image/hard
    Video : /video/easy  /video/medium  /video/hard

Start:
    uvicorn server.app:app --host 0.0.0.0 --port 7860

Environment variables:
    FRAUD_SEED   — RNG seed (default: 42)
    PRELOAD      — "1" to preload all datasets at startup (recommended)

Usage:
    # Development (with auto-reload):
    uvicorn server.app:app --reload --host 0.0.0.0 --port 7860

    # Production:
    uvicorn server.app:app --host 0.0.0.0 --port 7860 --workers 4

    # Or run directly:
    python -m server.app
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    from ..models import ContentDetectorAction, ContentDetectorObservation
except ImportError:
    from models import ContentDetectorAction, ContentDetectorObservation

from dataset import TASK_CONFIGS
from image_dataset import IMAGE_TASK_CONFIGS
from video_dataset import VIDEO_TASK_CONFIGS

_SEED = int(os.environ["FRAUD_SEED"]) if os.environ.get("FRAUD_SEED") else 42
_PRELOAD = os.environ.get("PRELOAD", "1") == "1"

# ---------------------------------------------------------------------------
# Pre-load datasets at startup
# ---------------------------------------------------------------------------

if _PRELOAD:
    print("Pre-loading HC3 text datasets …")
    from server.ai_content_detector_env_environment import _get_samples
    for _task in ["easy", "medium", "hard"]:
        try:
            _get_samples(_task, seed=_SEED)
        except Exception as e:
            print(f"  WARNING: could not preload text '{_task}': {e}")

    print("Pre-loading image datasets …")
    from server.image_environment import _get_image_samples
    for _task in ["easy", "medium", "hard"]:
        try:
            _get_image_samples(_task, seed=_SEED)
        except Exception as e:
            print(f"  WARNING: could not preload image '{_task}': {e}")

    print("Pre-loading video datasets …")
    from server.video_environment import _get_video_samples
    for _task in ["easy", "medium", "hard"]:
        try:
            _get_video_samples(_task, seed=_SEED)
        except Exception as e:
            print(f"  WARNING: could not preload video '{_task}': {e}")

    print("  All datasets ready.")

# ---------------------------------------------------------------------------
# Create one sub-app per modality × task using OpenEnv create_app
# ---------------------------------------------------------------------------

from openenv.core.env_server.http_server import create_app
from server.ai_content_detector_env_environment import AIContentDetectorEnvironment
from server.image_environment import AIImageDetectorEnvironment
from server.video_environment import AIVideoDetectorEnvironment


def _make_factory(env_cls, task: str):
    def factory():
        return env_cls(task=task, seed=_SEED)
    return factory


# Text tasks
easy_app   = create_app(_make_factory(AIContentDetectorEnvironment, "easy"),   ContentDetectorAction, ContentDetectorObservation, env_name="ai_detector_easy",   max_concurrent_envs=10)
medium_app = create_app(_make_factory(AIContentDetectorEnvironment, "medium"), ContentDetectorAction, ContentDetectorObservation, env_name="ai_detector_medium", max_concurrent_envs=10)
hard_app   = create_app(_make_factory(AIContentDetectorEnvironment, "hard"),   ContentDetectorAction, ContentDetectorObservation, env_name="ai_detector_hard",   max_concurrent_envs=10)

# Image tasks
img_easy_app   = create_app(_make_factory(AIImageDetectorEnvironment, "easy"),   ContentDetectorAction, ContentDetectorObservation, env_name="ai_image_easy",   max_concurrent_envs=10)
img_medium_app = create_app(_make_factory(AIImageDetectorEnvironment, "medium"), ContentDetectorAction, ContentDetectorObservation, env_name="ai_image_medium", max_concurrent_envs=10)
img_hard_app   = create_app(_make_factory(AIImageDetectorEnvironment, "hard"),   ContentDetectorAction, ContentDetectorObservation, env_name="ai_image_hard",   max_concurrent_envs=10)

# Video tasks
vid_easy_app   = create_app(_make_factory(AIVideoDetectorEnvironment, "easy"),   ContentDetectorAction, ContentDetectorObservation, env_name="ai_video_easy",   max_concurrent_envs=10)
vid_medium_app = create_app(_make_factory(AIVideoDetectorEnvironment, "medium"), ContentDetectorAction, ContentDetectorObservation, env_name="ai_video_medium", max_concurrent_envs=10)
vid_hard_app   = create_app(_make_factory(AIVideoDetectorEnvironment, "hard"),   ContentDetectorAction, ContentDetectorObservation, env_name="ai_video_hard",   max_concurrent_envs=10)

# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="AI Content Detector — OpenEnv",
    description=(
        "Classify text, images, and videos as human-created, AI-assisted, or AI-generated. "
        "Backed by the HC3 corpus (text) and PIL/imageio feature extraction (images/videos)."
    ),
    version="1.0.0",
)

# Mount static files (web UI)
_static_dir = Path(__file__).parent.parent / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")

# Analysis API router
from server.analyze import router as analyze_router
app.include_router(analyze_router)

# Text sub-apps
app.mount("/easy",   easy_app)
app.mount("/medium", medium_app)
app.mount("/hard",   hard_app)

# Image sub-apps
app.mount("/image/easy",   img_easy_app)
app.mount("/image/medium", img_medium_app)
app.mount("/image/hard",   img_hard_app)

# Video sub-apps
app.mount("/video/easy",   vid_easy_app)
app.mount("/video/medium", vid_medium_app)
app.mount("/video/hard",   vid_hard_app)


@app.get("/", response_class=HTMLResponse)
def root():
    def _rows(configs, domain_key):
        out = ""
        for task, cfg in configs.items():
            out += (
                f"<tr><td><b>{task}</b></td>"
                f"<td>{cfg.get(domain_key, cfg.get('domain', ''))}</td>"
                f"<td>{cfg['episode_length']}</td>"
                f"<td>{cfg['description']}</td></tr>\n"
            )
        return out

    return f"""
    <html><head><title>AI Content Detector — OpenEnv</title></head>
    <body>
    <h1>AI Content Detector</h1>
    <p>Classify <b>text / images / videos</b> as human, AI-assisted, or AI-generated.</p>
    <h2>Text Tasks</h2>
    <table border="1" cellpadding="6">
      <tr><th>Task</th><th>Domain</th><th>Episode</th><th>Description</th></tr>
      {_rows(TASK_CONFIGS, 'hc3_subset')}
    </table>
    <h2>Image Tasks</h2>
    <table border="1" cellpadding="6">
      <tr><th>Task</th><th>Domain</th><th>Episode</th><th>Description</th></tr>
      {_rows(IMAGE_TASK_CONFIGS, 'domain')}
    </table>
    <h2>Video Tasks</h2>
    <table border="1" cellpadding="6">
      <tr><th>Task</th><th>Domain</th><th>Episode</th><th>Description</th></tr>
      {_rows(VIDEO_TASK_CONFIGS, 'domain')}
    </table>
    <h2>Endpoints</h2>
    <ul>
      <li>Text  : /easy /medium /hard</li>
      <li>Image : /image/easy /image/medium /image/hard</li>
      <li>Video : /video/easy /video/medium /video/hard</li>
      <li><a href="/config">/config</a> | <a href="/health">/health</a> | <a href="/ui">/ui</a></li>
    </ul>
    </body></html>
    """


@app.get("/ui", response_class=FileResponse, include_in_schema=False)
def ui():
    """Serve the web UI for uploading and analyzing text, images, and videos."""
    html_path = _static_dir / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>UI not found</h1>", status_code=404)
    return FileResponse(str(html_path))


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "modalities": ["text", "image", "video"],
        "tasks": list(TASK_CONFIGS.keys()),
    }


@app.get("/config")
def config():
    return {
        "tasks": TASK_CONFIGS,
        "action_space": {
            "0": "accept (human)",
            "1": "flag (AI-assisted)",
            "2": "reject (AI-generated)",
        },
        "label_space": {
            "0": "human",
            "1": "ai_assisted",
            "2": "ai_generated",
        },
        "feature_dim": 10,
        "reward_table": {
            "accept×human": +1.0, "accept×ai_assisted": -8.0, "accept×ai_generated": -15.0,
            "flag×human": -3.0,   "flag×ai_assisted": +5.0,   "flag×ai_generated": +3.0,
            "reject×human": -10.0, "reject×ai_assisted": +4.0, "reject×ai_generated": +10.0,
        },
    }


# ---------------------------------------------------------------------------
# Session store — top-level /reset, /step, /state, /ws
# ---------------------------------------------------------------------------

# In-memory sessions: session_id → environment instance
_sessions: dict[str, object] = {}


class ResetRequest(BaseModel):
    task: str = "easy"
    modality: str = "text"
    seed: int | None = None


class StepRequest(BaseModel):
    session_id: str
    decision: int


def _create_env(modality: str, task: str):
    """Instantiate the right environment class for the given modality and task."""
    if modality == "image":
        return AIImageDetectorEnvironment(task=task, seed=_SEED)
    elif modality == "video":
        return AIVideoDetectorEnvironment(task=task, seed=_SEED)
    else:
        return AIContentDetectorEnvironment(task=task, seed=_SEED)


@app.post("/reset", tags=["env"])
def reset(req: ResetRequest = Body(default=ResetRequest())):
    """
    Start a new episode. Body is optional — omit it to use defaults (task=easy, modality=text).

    Returns a ``session_id`` to pass to subsequent ``/step`` and ``/state`` calls.
    """
    env = _create_env(req.modality, req.task)
    obs = env.reset(seed=req.seed)
    session_id = str(uuid4())
    _sessions[session_id] = env
    return {"session_id": session_id, "observation": obs.model_dump()}


@app.post("/step", tags=["env"])
def step(req: StepRequest):
    """
    Submit an action for the active episode.

    ``decision``: 0 = accept (human), 1 = flag (AI-assisted), 2 = reject (AI-generated).
    """
    env = _sessions.get(req.session_id)
    if env is None:
        raise HTTPException(status_code=404, detail="Session not found. Call /reset first.")
    if not (0 <= req.decision <= 2):
        raise HTTPException(status_code=422, detail="decision must be 0, 1, or 2.")
    action = ContentDetectorAction(decision=req.decision)
    obs = env.step(action)
    return {"session_id": req.session_id, "observation": obs.model_dump()}


@app.get("/state", tags=["env"])
def state(session_id: str | None = None):
    """Return the current episode state (episode_id, step_count) for a session.

    Pass ``session_id`` as a query parameter: ``GET /state?session_id=<uuid>``
    """
    if not session_id:
        raise HTTPException(
            status_code=400,
            detail="session_id query parameter is required. Example: GET /state?session_id=<uuid>",
        )
    env = _sessions.get(session_id)
    if env is None:
        raise HTTPException(status_code=404, detail="Session not found. Call /reset first.")
    s = env.state
    return {"session_id": session_id, "episode_id": s.episode_id, "step_count": s.step_count}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket interface — send JSON messages of the form::

        {"type": "reset",  "task": "easy", "modality": "text", "seed": null}
        {"type": "step",   "session_id": "<id>", "decision": 0}
        {"type": "state",  "session_id": "<id>"}

    Each message returns a JSON response with ``"type"`` set to the same
    command name, or ``"error"`` on failure.
    """
    await websocket.accept()
    active_session_id: str | None = None
    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type")

            if msg_type == "reset":
                modality = data.get("modality", "text")
                task = data.get("task", "easy")
                seed = data.get("seed")
                env = _create_env(modality, task)
                obs = env.reset(seed=seed)
                active_session_id = str(uuid4())
                _sessions[active_session_id] = env
                await websocket.send_json({
                    "type": "reset",
                    "session_id": active_session_id,
                    "observation": obs.model_dump(),
                })

            elif msg_type == "step":
                sid = data.get("session_id", active_session_id)
                env = _sessions.get(sid) if sid else None
                if env is None:
                    await websocket.send_json({"type": "error", "detail": "Session not found. Send a reset message first."})
                    continue
                decision = data.get("decision")
                if decision is None or decision not in (0, 1, 2):
                    await websocket.send_json({"type": "error", "detail": "Missing or invalid 'decision' (must be 0, 1, or 2)."})
                    continue
                action = ContentDetectorAction(decision=decision)
                obs = env.step(action)
                await websocket.send_json({
                    "type": "step",
                    "session_id": sid,
                    "observation": obs.model_dump(),
                })

            elif msg_type == "state":
                sid = data.get("session_id", active_session_id)
                env = _sessions.get(sid) if sid else None
                if env is None:
                    await websocket.send_json({"type": "error", "detail": "Session not found. Send a reset message first."})
                    continue
                s = env.state
                await websocket.send_json({
                    "type": "state",
                    "session_id": sid,
                    "episode_id": s.episode_id,
                    "step_count": s.step_count,
                })

            else:
                await websocket.send_json({"type": "error", "detail": f"Unknown message type: {msg_type!r}. Expected 'reset', 'step', or 'state'."})

    except WebSocketDisconnect:
        pass


def main(host: str = "0.0.0.0", port: int = 7860) -> None:
    """
    Entry point for direct execution.

        uv run --project . server
        python -m server.app
    """
    import uvicorn
    print(f"Starting AI Content Detector server on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    main(port=args.port)
