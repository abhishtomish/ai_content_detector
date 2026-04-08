#!/usr/bin/env python3
"""
Heuristic statistical baseline for the AI Content Detector environment.

Uses the same 10-feature vector to score text samples with hand-tuned
thresholds. Serves as a fast sanity-check and performance baseline
before training an RL agent.

Run:
    python heuristic.py                  # easy task
    python heuristic.py --task medium
    python heuristic.py --all
"""

from __future__ import annotations

import argparse
from dataset import TASK_CONFIGS, load_samples, _extract_features, ACTION_NAMES
from environment import AIContentEnv
from grader import ContentGrader


def heuristic_decision(features: list[float], task: str = "easy") -> int:
    """
    Score-based classification using the feature vector.

    A combined 'AI score' (0–1) drives the decision:
        ≥ 0.65 → reject (fully AI)
        ≥ 0.35 → flag   (AI-assisted)
        <  0.35 → accept (human)

    Features masked in harder tasks default to 0.5 (neutral contribution).
    """
    # Weighted sum — features with clearer AI signal get higher weight
    weights = [
        0.08,  # 0: avg word length
        0.15,  # 1: pronoun deficit          (masked in medium/hard)
        0.07,  # 2: avg sentence length
        0.10,  # 3: sentence uniformity       (masked in hard)
        0.18,  # 4: hedge phrase density      (masked in hard)
        0.10,  # 5: list structure
        0.12,  # 6: contraction deficit       (masked in medium/hard)
        0.12,  # 7: formal transition density (masked in hard)
        0.05,  # 8: special punctuation
        0.03,  # 9: text length
    ]
    ai_score = sum(w * f for w, f in zip(weights, features))

    if ai_score >= 0.65:
        return 2   # reject
    if ai_score >= 0.35:
        return 1   # flag
    return 0       # accept


def run_baseline(task: str = "easy") -> dict:
    cfg = TASK_CONFIGS[task]
    print("=" * 65)
    print(f"  AI Content Detector — Heuristic Baseline  [{task.upper()}]")
    print("=" * 65)
    print(f"  Domain   : {cfg['hc3_subset']}")
    print(f"  Task     : {cfg['description']}")
    print()

    env = AIContentEnv.from_task(task=task, seed=42)
    grader = ContentGrader(task=task)

    env.reset()
    step = 0
    action_counts = {0: 0, 1: 0, 2: 0}
    result_counts: dict[str, int] = {}
    last_result = None

    while not env.done:
        step += 1
        features = env._current.to_feature_vector(task)
        decision = heuristic_decision(features, task=task)
        action_counts[decision] += 1

        last_result = env.step(decision)
        result_counts[last_result.result_label] = (
            result_counts.get(last_result.result_label, 0) + 1
        )
        true_label = last_result.sample.label
        grader.update(decision, true_label)

        if step % 25 == 0:
            print(
                f"  Step {step:>3} | "
                f"reward {last_result.reward:+.1f} | "
                f"F1 {last_result.macro_f1:.3f} | "
                f"ai_recall {last_result.ai_recall:.3f} | "
                f"acc {last_result.accuracy:.3f}"
            )

    if last_result is None:
        return {}

    report = grader.report()
    print()
    print("=" * 65)
    print("  Episode Complete")
    print("=" * 65)
    print(f"  Samples evaluated  : {step}")
    print(f"  Total reward       : {last_result.cumulative_reward:+.2f}")
    print(f"  Macro F1           : {last_result.macro_f1:.4f}")
    print(f"  Accuracy           : {last_result.accuracy:.4f}")
    print(f"  AI Recall          : {last_result.ai_recall:.4f}")
    print(f"  Task score (0–1)   : {report['score']:.4f}")
    print(f"  AI caught          : {last_result.ai_caught}")
    print(f"  False accusations  : {last_result.false_accusations}")
    print()
    print("  Action breakdown:")
    for k, v in action_counts.items():
        print(f"    {ACTION_NAMES[k]:>12} : {v:>4} ({v/step:.1%})")
    print()
    print("  Outcome breakdown:")
    for k, v in sorted(result_counts.items()):
        print(f"    {k:<30} : {v:>4}")
    print()
    print("  Per-class F1:")
    print(f"    human        : {report['f1_human']:.4f}")
    print(f"    ai_assisted  : {report['f1_ai_assisted']:.4f}")
    print(f"    ai_generated : {report['f1_ai_generated']:.4f}")
    print("=" * 65)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["easy", "medium", "hard"], default="easy")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    tasks = ["easy", "medium", "hard"] if args.all else [args.task]
    scores = []
    for t in tasks:
        r = run_baseline(t)
        if r:
            scores.append(r["score"])
        print()

    if len(scores) > 1:
        print(f"  Overall score (avg): {sum(scores)/len(scores):.4f}")
