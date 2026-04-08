"""
OpenEnv-compatible server-side environment for AI video detection.
Mirrors image_environment.py — same API, video temporal features.
"""

from __future__ import annotations

import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).parent.parent))

from video_dataset import (
    VIDEO_TASK_CONFIGS,
    VideoSample,
    VideoSampleSampler,
    load_video_samples,
)
from grader import ContentGrader

try:
    from ..models import ContentDetectorAction, ContentDetectorObservation
except ImportError:
    from models import ContentDetectorAction, ContentDetectorObservation

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import EnvironmentMetadata, State


_VIDEO_CACHE: dict[str, list] = {}


def _get_video_samples(task: str, seed: int = 42) -> list[VideoSample]:
    if task not in _VIDEO_CACHE:
        _VIDEO_CACHE[task] = load_video_samples(task, seed=seed, max_per_class=100)
    return _VIDEO_CACHE[task]


_LABEL_NAMES = {0: "human", 1: "ai_assisted", 2: "ai_generated"}

_REWARD: dict[tuple[int, int], float] = {
    (0, 0): +1.0,  (0, 1): -8.0,  (0, 2): -15.0,
    (1, 0): -3.0,  (1, 1): +5.0,  (1, 2): +3.0,
    (2, 0): -10.0, (2, 1): +4.0,  (2, 2): +10.0,
}


def _result_label(action: int, true_label: int) -> str:
    if action == true_label:
        return f"correct_{_LABEL_NAMES[true_label]}"
    if action == 0 and true_label > 0:
        return "false_negative"
    if action > 0 and true_label == 0:
        return "false_positive"
    return "misclassified"


class AIVideoDetectorEnvironment(Environment):
    """
    OpenEnv environment for AI-generated video detection.

    Actions: 0=accept (real), 1=flag (partially AI), 2=reject (fully AI-generated)
    Tasks:   easy / medium / hard  (mounted at /video/easy, /video/medium, /video/hard)
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self, task: str = "easy", seed: int | None = None) -> None:
        super().__init__()
        self._task = task
        self._seed = seed
        self._cfg = VIDEO_TASK_CONFIGS[task]

        self._sampler: VideoSampleSampler | None = None
        self._current: VideoSample | None = None
        self._grader = ContentGrader(task=task)
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._confusion: list[list[int]] = [[0] * 3 for _ in range(3)]
        self._cumulative_reward = 0.0

    def reset(self, seed: int | None = None, episode_id: str | None = None, **kwargs) -> ContentDetectorObservation:
        _seed = seed if seed is not None else self._seed
        samples = _get_video_samples(self._task, seed=_seed or 42)

        self._sampler = VideoSampleSampler(
            samples, episode_length=self._cfg["episode_length"], seed=_seed
        )
        self._sampler.reset()
        self._grader.reset()
        self._state = State(episode_id=episode_id or str(uuid4()), step_count=0)
        self._confusion = [[0] * 3 for _ in range(3)]
        self._cumulative_reward = 0.0

        self._current = self._sampler.next()
        return self._build_obs(reward=0.0, last_result=None, done=False)

    def step(self, action: ContentDetectorAction, **kwargs) -> ContentDetectorObservation:
        if self._sampler is None or self._current is None:
            raise RuntimeError("Call reset() before step().")

        sample = self._current
        decision = action.decision
        true_label = sample.label
        reward = _REWARD[(decision, true_label)]
        result_label = _result_label(decision, true_label)

        self._cumulative_reward += reward
        self._state.step_count += 1
        self._confusion[true_label][decision] += 1
        self._grader.update(decision, true_label)

        done = self._sampler.done
        if not done:
            self._current = self._sampler.next()

        return self._build_obs(reward=reward, last_result=result_label, done=done)

    @property
    def state(self) -> State:
        return self._state

    def get_metadata(self) -> EnvironmentMetadata:
        return EnvironmentMetadata(
            name="AIVideoDetectorEnvironment",
            description=(
                "Classify video clips as real camera footage, partially AI-edited, "
                "or fully AI-generated. Temporal features extracted via PIL frame analysis."
            ),
            version="1.0.0",
        )

    def _build_obs(self, reward: float, last_result: str | None, done: bool) -> ContentDetectorObservation:
        sample = self._current
        step = self._state.step_count
        macro_f1, ai_recall, accuracy = self._compute_metrics()
        task_score = self._grader.score() if done else None
        ai_caught = sum(self._confusion[r][c] for r in [1, 2] for c in [1, 2])
        false_acc = self._confusion[0][1] + self._confusion[0][2]

        return ContentDetectorObservation(
            features=sample.to_feature_vector(self._task),
            text_excerpt=sample.description,
            human_readable=sample.to_human_readable(self._task),
            task=self._task,
            domain=sample.domain,
            last_action_result=last_result,
            episode_accuracy=round(accuracy, 4),
            episode_ai_recall=round(ai_recall, 4),
            episode_f1=round(macro_f1, 4),
            total_samples=step,
            ai_caught=ai_caught,
            false_accusations=false_acc,
            done=done,
            reward=reward,
            metadata={
                "modality": "video",
                "step": step,
                "episode_id": self._state.episode_id,
                "cumulative_reward": round(self._cumulative_reward, 2),
                "task_description": self._cfg["description"],
                "task_score": task_score,
                **(self._grader.report() if done else {}),
            },
        )

    def _compute_metrics(self) -> tuple[float, float, float]:
        labels = [0, 1, 2]
        f1s = []
        for c in labels:
            tp = self._confusion[c][c]
            col_sum = sum(self._confusion[r][c] for r in labels)
            row_sum = sum(self._confusion[c][a] for a in labels)
            p = tp / col_sum if col_sum > 0 else 0.0
            r = tp / row_sum if row_sum > 0 else 0.0
            f1s.append(2 * p * r / (p + r) if (p + r) > 0 else 0.0)
        macro_f1 = sum(f1s) / 3
        ai_total = sum(self._confusion[r][c] for r in [1, 2] for c in labels)
        ai_caught_n = sum(self._confusion[r][c] for r in [1, 2] for c in [1, 2])
        ai_recall = ai_caught_n / ai_total if ai_total > 0 else 0.0
        total = sum(self._confusion[r][c] for r in labels for c in labels)
        correct = sum(self._confusion[c][c] for c in labels)
        accuracy = correct / total if total > 0 else 0.0
        return macro_f1, ai_recall, accuracy
