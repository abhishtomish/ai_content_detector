"""AI Content Detector Environment — OpenEnv."""

from .client import AIDetectorClient
from .models import ContentDetectorAction, ContentDetectorObservation

__all__ = [
    "ContentDetectorAction",
    "ContentDetectorObservation",
    "AIDetectorClient",
    # Scaffold-compatible aliases
    "AiContentDetectorAction",
    "AiContentDetectorObservation",
    "AiContentDetectorEnv",
]

# Scaffold aliases
AiContentDetectorAction = ContentDetectorAction
AiContentDetectorObservation = ContentDetectorObservation
AiContentDetectorEnv = AIDetectorClient
