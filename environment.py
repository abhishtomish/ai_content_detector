"""
Standalone local RL environment for AI Content Detection.

Gym-style reset/step interface — no server required.
Used directly by train.py and heuristic.py.

For the full OpenEnv-compatible server see server/detector_environment.py.

Reward table (decision × true_label):
    accept  × human        → +1.0
    accept  × ai_assisted  → -8.0
    accept  × ai_generated → -15.0
    flag    × human        → -3.0
    flag    × ai_assisted  → +5.0
    flag    × ai_generated → +3.0
    reject  × human        → -10.0
    reject  × ai_assisted  → +4.0
    reject  × ai_generated → +10.0
"""

from __future__ import annotations

from dataclasses import dataclass

from dataset import (
    TASK_CONFIGS,
    LABEL_NAMES,
    ACTION_NAMES,
    TextSample,
    TextSampleSampler,
    load_samples,
)

FEATURE_DIM = 10
NUM_ACTIONS = 3   # 0=accept, 1=flag, 2=reject

# Reward table: (action, true_label) → reward
_REWARD: dict[tuple[int, int], float] = {
    (0, 0): +1.0,   # accept human     — correct
    (0, 1): -8.0,   # accept ai_assist — missed
    (0, 2): -15.0,  # accept ai_gen    — serious breach
    (1, 0): -3.0,   # flag human       — unfair suspicion
    (1, 1): +5.0,   # flag ai_assist   — correctly caught
    (1, 2): +3.0,   # flag ai_gen      — soft catch
    (2, 0): -10.0,  # reject human     — false accusation
    (2, 1): +4.0,   # reject ai_assist — correct hard block
    (2, 2): +10.0,  # reject ai_gen    — definitive catch
}

def _result_label(action: int, true_label: int) -> str:
    if action == true_label:
        return f"correct_{LABEL_NAMES[true_label]}"
    if action == 0 and true_label > 0:
        return "false_negative"
    if action > 0 and true_label == 0:
        return "false_positive"
    return f"misclassified"


@dataclass
class StepResult:
    features: list[float]
    human_readable: str
    reward: float
    done: bool
    result_label: str
    macro_f1: float
    ai_recall: float
    accuracy: float
    ai_caught: int
    false_accusations: int
    step: int
    cumulative_reward: float
    sample: TextSample
    task: str


class AIContentEnv:
    """
    Gym-style environment for AI-generated content detection.

    Usage:
        env = AIContentEnv.from_task(task="easy", seed=42)
        features = env.reset()
        while not env.done:
            action = agent(features)        # 0 / 1 / 2
            result = env.step(action)
            features = result.features
    """

    def __init__(self, sampler: TextSampleSampler, task: str = "easy") -> None:
        self._sampler = sampler
        self._task = task
        self._current: TextSample | None = None

        # Confusion matrix for metrics
        self._confusion: list[list[int]] = [[0] * 3 for _ in range(3)]
        self._step = 0
        self._cumulative_reward = 0.0

    @classmethod
    def from_task(
        cls,
        task: str = "easy",
        seed: int = 42,
        max_per_class: int = 500,
    ) -> "AIContentEnv":
        cfg = TASK_CONFIGS[task]
        samples = load_samples(task, seed=seed, max_per_class=max_per_class)
        sampler = TextSampleSampler(
            samples, episode_length=cfg["episode_length"], seed=seed
        )
        return cls(sampler, task=task)

    # ------------------------------------------------------------------
    # Gym-style API
    # ------------------------------------------------------------------

    def reset(self, seed: int | None = None) -> list[float]:
        self._sampler.reset(seed=seed)
        self._confusion = [[0] * 3 for _ in range(3)]
        self._step = 0
        self._cumulative_reward = 0.0
        self._current = self._sampler.next()
        return self._current.to_feature_vector(self._task)

    def step(self, action: int) -> StepResult:
        if self._current is None:
            raise RuntimeError("Call reset() before step().")

        sample = self._current
        true_label = sample.label
        reward = _REWARD[(action, true_label)]
        label = _result_label(action, true_label)

        self._cumulative_reward += reward
        self._step += 1
        self._confusion[true_label][action] += 1

        done = self._sampler.done
        if not done:
            self._current = self._sampler.next()

        macro_f1, ai_recall, accuracy = self._compute_metrics()
        ai_caught = sum(self._confusion[r][c] for r in [1, 2] for c in [1, 2])
        false_acc = self._confusion[0][1] + self._confusion[0][2]

        return StepResult(
            features=(
                self._current.to_feature_vector(self._task)
                if not done
                else [0.5] * FEATURE_DIM
            ),
            human_readable=(
                self._current.to_human_readable(self._task) if not done else ""
            ),
            reward=reward,
            done=done,
            result_label=label,
            macro_f1=macro_f1,
            ai_recall=ai_recall,
            accuracy=accuracy,
            ai_caught=ai_caught,
            false_accusations=false_acc,
            step=self._step,
            cumulative_reward=self._cumulative_reward,
            sample=sample,
            task=self._task,
        )

    @property
    def done(self) -> bool:
        return self._sampler.done

    @property
    def current_human_readable(self) -> str:
        if self._current is None:
            return ""
        return self._current.to_human_readable(self._task)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def _compute_metrics(self) -> tuple[float, float, float]:
        labels = [0, 1, 2]
        # Per-class F1
        f1s = []
        for c in labels:
            tp = self._confusion[c][c]
            col_sum = sum(self._confusion[r][c] for r in labels)
            row_sum = sum(self._confusion[c][a] for a in labels)
            p = tp / col_sum if col_sum > 0 else 0.0
            r = tp / row_sum if row_sum > 0 else 0.0
            f1s.append(2 * p * r / (p + r) if (p + r) > 0 else 0.0)

        macro_f1 = sum(f1s) / 3

        # AI recall
        ai_total = sum(self._confusion[r][c] for r in [1, 2] for c in labels)
        ai_caught = sum(self._confusion[r][c] for r in [1, 2] for c in [1, 2])
        ai_recall = ai_caught / ai_total if ai_total > 0 else 0.0

        # Accuracy
        total = sum(self._confusion[r][c] for r in labels for c in labels)
        correct = sum(self._confusion[c][c] for c in labels)
        accuracy = correct / total if total > 0 else 0.0

        return macro_f1, ai_recall, accuracy
