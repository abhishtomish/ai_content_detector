"""
WebSocket client for the AI Content Detector OpenEnv environment.

Example (sync):
    with AIDetectorClient(base_url="http://localhost:7860/easy") as client:
        result = client.reset()
        while not result.done:
            result = client.step(ContentDetectorAction(decision=1))
            print(result.observation.episode_f1)
"""

from __future__ import annotations

from typing import Any, Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

try:
    from .models import ContentDetectorAction, ContentDetectorObservation
except ImportError:
    from models import ContentDetectorAction, ContentDetectorObservation


class AIDetectorClient(
    EnvClient[ContentDetectorAction, ContentDetectorObservation, State]
):
    """
    OpenEnv client for the AI Content Detector environment.

    Connects to a running server (text, image, or video modality) via WebSocket.
    Each instance manages one persistent episode session.

    Example:
        >>> with AIDetectorClient(base_url="http://localhost:7860/easy") as client:
        ...     result = client.reset()
        ...     while not result.done:
        ...         result = client.step(ContentDetectorAction(decision=2))
        ...         print(f"reward={result.reward:.1f}  F1={result.observation.episode_f1:.3f}")

    Example (image task):
        >>> with AIDetectorClient(base_url="http://localhost:7860/image/medium") as client:
        ...     result = client.reset()
        ...     result = client.step(ContentDetectorAction(decision=0))
    """

    def _step_payload(self, action: ContentDetectorAction) -> Dict[str, Any]:
        return {"decision": action.decision}

    def _parse_result(self, payload: Dict[str, Any]) -> StepResult[ContentDetectorObservation]:
        obs_data = payload.get("observation", payload)
        obs = ContentDetectorObservation(
            features=obs_data.get("features", [0.5] * 10),
            text_excerpt=obs_data.get("text_excerpt", ""),
            human_readable=obs_data.get("human_readable", ""),
            task=obs_data.get("task", "easy"),
            domain=obs_data.get("domain", ""),
            last_action_result=obs_data.get("last_action_result"),
            episode_accuracy=obs_data.get("episode_accuracy", 0.0),
            episode_ai_recall=obs_data.get("episode_ai_recall", 0.0),
            episode_f1=obs_data.get("episode_f1", 0.0),
            total_samples=obs_data.get("total_samples", 0),
            ai_caught=obs_data.get("ai_caught", 0),
            false_accusations=obs_data.get("false_accusations", 0),
            done=payload.get("done", False),
            reward=payload.get("reward"),
            metadata=obs_data.get("metadata", {}),
        )
        return StepResult(
            observation=obs,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict[str, Any]) -> State:
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )


# Scaffold-compatible alias
AiContentDetectorEnv = AIDetectorClient
