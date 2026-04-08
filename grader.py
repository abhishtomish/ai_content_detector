"""
Task grader for the AI Content Detector environment.

Tracks a full 3×3 confusion matrix (decision × true label) and computes
a 0.0–1.0 score at episode end. Harder tasks weight AI recall more heavily
since detecting AI content with fewer linguistic signals is the challenge.

Usage:
    grader = ContentGrader(task="easy")
    grader.update(action=2, true_label=2)   # per-step
    ...
    score = grader.score()                  # 0.0–1.0 at episode end
"""

from __future__ import annotations

from dataclasses import dataclass, field

LABELS = [0, 1, 2]   # 0=human, 1=ai_assisted, 2=ai_generated
ACTIONS = [0, 1, 2]  # 0=accept, 1=flag, 2=reject

# Score formula weights per task
_SCORE_WEIGHTS: dict[str, dict[str, float]] = {
    "easy":   {"macro_f1": 1.00, "ai_recall": 0.00},
    "medium": {"macro_f1": 0.65, "ai_recall": 0.35},
    "hard":   {"macro_f1": 0.30, "ai_recall": 0.70},
}


@dataclass
class ContentGrader:
    """
    Episode-level grader for one content-detection task.

    Tracks a 3×3 confusion matrix and computes a 0.0–1.0 score.

    Args:
        task: 'easy', 'medium', or 'hard'
    """

    task: str = "easy"

    # confusion[true_label][predicted_class]
    # predicted 0 = accepted (human), 1 = flagged, 2 = rejected
    confusion: list[list[int]] = field(
        default_factory=lambda: [[0] * 3 for _ in range(3)]
    )

    def reset(self) -> None:
        self.confusion = [[0] * 3 for _ in range(3)]

    def update(self, action: int, true_label: int) -> None:
        """
        Record one step outcome.

        The 'predicted class' maps action to the class the agent believes it is:
            action 0 (accept)  → predicted class 0 (human)
            action 1 (flag)    → predicted class 1 (ai_assisted)
            action 2 (reject)  → predicted class 2 (ai_generated)
        """
        predicted = action  # action directly maps to label prediction
        self.confusion[true_label][predicted] += 1

    # ------------------------------------------------------------------
    # Per-class metrics
    # ------------------------------------------------------------------

    def _precision(self, cls: int) -> float:
        tp = self.confusion[cls][cls]
        col_sum = sum(self.confusion[r][cls] for r in LABELS)
        return tp / col_sum if col_sum > 0 else 0.0

    def _recall(self, cls: int) -> float:
        tp = self.confusion[cls][cls]
        row_sum = sum(self.confusion[cls][c] for c in ACTIONS)
        return tp / row_sum if row_sum > 0 else 0.0

    def _f1(self, cls: int) -> float:
        p, r = self._precision(cls), self._recall(cls)
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    # ------------------------------------------------------------------
    # Episode-level metrics
    # ------------------------------------------------------------------

    @property
    def macro_f1(self) -> float:
        """Macro-averaged F1 across all 3 classes."""
        return sum(self._f1(c) for c in LABELS) / 3

    @property
    def accuracy(self) -> float:
        total = sum(self.confusion[r][c] for r in LABELS for c in ACTIONS)
        correct = sum(self.confusion[c][c] for c in LABELS)
        return correct / total if total > 0 else 0.0

    @property
    def ai_recall(self) -> float:
        """Recall for AI content: fraction of AI samples (label 1 or 2) caught (action 1 or 2)."""
        ai_total = sum(self.confusion[r][c] for r in [1, 2] for c in ACTIONS)
        ai_caught = sum(self.confusion[r][c] for r in [1, 2] for c in [1, 2])
        return ai_caught / ai_total if ai_total > 0 else 0.0

    @property
    def false_accusation_rate(self) -> float:
        """Fraction of human samples (label 0) that were flagged or rejected."""
        human_total = sum(self.confusion[0][c] for c in ACTIONS)
        flagged = self.confusion[0][1] + self.confusion[0][2]
        return flagged / human_total if human_total > 0 else 0.0

    def score(self) -> float:
        """
        Compute the task score in [0.0, 1.0].

        - easy  : pure macro F1 (balanced quality across all 3 classes)
        - medium: 65% F1 + 35% AI recall (harder to catch AI in formal writing)
        - hard  : 30% F1 + 70% AI recall (minimal features — catching AI is the win)
        """
        w = _SCORE_WEIGHTS.get(self.task, _SCORE_WEIGHTS["easy"])
        raw = w["macro_f1"] * self.macro_f1 + w["ai_recall"] * self.ai_recall
        return round(min(raw, 1.0), 4)

    def report(self) -> dict:
        return {
            "task": self.task,
            "score": self.score(),
            "macro_f1": round(self.macro_f1, 4),
            "accuracy": round(self.accuracy, 4),
            "ai_recall": round(self.ai_recall, 4),
            "false_accusation_rate": round(self.false_accusation_rate, 4),
            "f1_human": round(self._f1(0), 4),
            "f1_ai_assisted": round(self._f1(1), 4),
            "f1_ai_generated": round(self._f1(2), 4),
            "confusion_matrix": self.confusion,
        }
