"""
Typed Pydantic models for the AI Content Detector OpenEnv environment.

Action space (3 decisions):
    0 — accept      : Content is human-written; publish/approve as-is
    1 — flag        : Suspicious — send for human review (soft block)
    2 — reject      : Fully AI-generated; decline/disqualify

Label space (3 ground-truth classes, hidden from agent):
    0 — human       : Written entirely by a human
    1 — ai_assisted : Mixed — human draft polished/extended by AI
    2 — ai_generated: Entirely produced by an LLM

Reward table (decision × label):
    accept  × human        → +1.0   (true negative — correct publish)
    accept  × ai_assisted  → -8.0   (missed AI contribution)
    accept  × ai_generated → -15.0  (serious integrity breach)
    flag    × human        → -3.0   (unfair suspicion — minor friction)
    flag    × ai_assisted  → +5.0   (correctly caught mixed content)
    flag    × ai_generated → +3.0   (caught AI but underconfident)
    reject  × human        → -10.0  (false accusation — reputation damage)
    reject  × ai_assisted  → +4.0   (correct hard block)
    reject  × ai_generated → +10.0  (definitive AI catch)
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from openenv.core.env_server.types import Action, Observation


# ---------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------

class ContentDetectorAction(Action):
    """
    Agent's classification decision on a text sample.

        0 — accept  : Approve as human-written
        1 — flag    : Send for human review (ambiguous / likely AI-assisted)
        2 — reject  : Decline as fully AI-generated
    """

    decision: int = Field(
        ...,
        ge=0,
        le=2,
        description="0=accept (human), 1=flag (AI-assisted), 2=reject (AI-generated)",
    )


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------

class ContentDetectorObservation(Observation):
    """
    Observation returned after each environment step.

    Contains:
    - 10-element statistical feature vector (some masked per task difficulty)
    - The actual text excerpt (natural language, for LLM agents)
    - Task metadata and running episode metrics

    The ground-truth label (0/1/2) is NEVER included — the agent must infer
    content origin from the observable signals alone.
    """

    # Statistical feature vector for RL agents (10 floats, masked per task)
    features: list[float] = Field(
        ...,
        description="10-element feature vector; masked features set to 0.5 (unknown)",
    )

    # Text content for LLM agents
    text_excerpt: str = Field(
        default="",
        description="The text sample to classify (may be truncated in harder tasks)",
    )

    # Structured prompt ready for LLM
    human_readable: str = Field(
        default="",
        description="Formatted classification prompt with context — use as LLM input",
    )

    # Task context
    task: str = Field(default="easy", description="Task difficulty: easy / medium / hard")
    domain: str = Field(default="", description="Content domain (e.g. reddit_eli5, finance)")

    # Outcome of the previous action (None on first step)
    last_action_result: str | None = Field(
        default=None,
        description=(
            "'true_human', 'true_ai_assisted', 'true_ai_generated', "
            "'false_positive', 'false_negative', or None on reset"
        ),
    )

    # Running episode metrics
    episode_accuracy: float = Field(default=0.0, description="Overall accuracy this episode")
    episode_ai_recall: float = Field(
        default=0.0, description="Recall for AI content (labels 1+2) this episode"
    )
    episode_f1: float = Field(default=0.0, description="Macro F1 across 3 classes")
    total_samples: int = Field(default=0, description="Samples evaluated this episode")
    ai_caught: int = Field(default=0, description="AI samples correctly flagged or rejected")
    false_accusations: int = Field(
        default=0, description="Human samples incorrectly flagged or rejected"
    )


# Aliases to match generated scaffold names (backwards compat)
AiContentDetectorAction = ContentDetectorAction
AiContentDetectorObservation = ContentDetectorObservation
