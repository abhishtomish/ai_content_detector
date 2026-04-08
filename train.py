#!/usr/bin/env python3
"""
REINFORCE training for the AI Content Detector environment.

Policy: Linear softmax (10 features → 3 actions)
Algorithm: REINFORCE with running-mean baseline, SGD + momentum

Run:
    python train.py                  # easy task
    python train.py --task medium
    python train.py --all            # all 3 tasks sequentially
"""

from __future__ import annotations

import argparse
import math
import random
import time
from dataset import TASK_CONFIGS, ACTION_NAMES
from environment import FEATURE_DIM, NUM_ACTIONS, AIContentEnv

# ── Hyper-parameters ─────────────────────────────────────────────────────────
NUM_EPISODES = 300
LEARNING_RATE = 0.01
MOMENTUM = 0.9
GAMMA = 0.99
ENTROPY_COEF = 0.02   # slightly higher — 3-class needs more exploration
PRINT_EVERY = 25
EVAL_EVERY = 50
SEED = 42
# ─────────────────────────────────────────────────────────────────────────────


def zeros(rows: int, cols: int) -> list[list[float]]:
    return [[0.0] * cols for _ in range(rows)]


def mat_vec(W: list[list[float]], x: list[float]) -> list[float]:
    return [sum(W[i][j] * x[j] for j in range(len(x))) for i in range(len(W))]


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def entropy(probs: list[float]) -> float:
    return -sum(p * math.log(p + 1e-12) for p in probs)


def sample_action(probs: list[float]) -> int:
    r = random.random()
    c = 0.0
    for i, p in enumerate(probs):
        c += p
        if r < c:
            return i
    return len(probs) - 1


def greedy_action(probs: list[float]) -> int:
    return max(range(len(probs)), key=lambda i: probs[i])


class LinearPolicy:
    def __init__(self, in_dim: int, out_dim: int, seed: int = 42) -> None:
        rng = random.Random(seed)
        scale = math.sqrt(2.0 / in_dim)
        self.W = [[rng.gauss(0, scale) for _ in range(in_dim)] for _ in range(out_dim)]
        self.b = [0.0] * out_dim
        self.vW = zeros(out_dim, in_dim)
        self.vb = [0.0] * out_dim

    def forward(self, x: list[float]) -> tuple[list[float], list[float]]:
        logits = [mat_vec(self.W, x)[i] + self.b[i] for i in range(len(self.b))]
        return logits, softmax(logits)

    def update(self, x, action, advantage, probs, lr, momentum, entropy_coef):
        n = len(self.b)
        g = [-probs[i] for i in range(n)]
        g[action] += 1.0
        h = entropy(probs)
        for i in range(n):
            g[i] += entropy_coef * (h - math.log(probs[i] + 1e-12))
        g = [advantage * gi for gi in g]
        for i in range(n):
            for j in range(len(x)):
                self.vW[i][j] = momentum * self.vW[i][j] + lr * g[i] * x[j]
                self.W[i][j] += self.vW[i][j]
            self.vb[i] = momentum * self.vb[i] + lr * g[i]
            self.b[i] += self.vb[i]


def compute_returns(rewards, gamma):
    G, returns = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return returns


def run_episode(env, policy, greedy=False):
    features = env.reset()
    traj = []
    result = None
    while not env.done:
        _, probs = policy.forward(features)
        action = greedy_action(probs) if greedy else sample_action(probs)
        result = env.step(action)
        traj.append((features, action, result.reward, probs))
        features = result.features
    stats = {
        "reward": result.cumulative_reward if result else 0.0,
        "f1": result.macro_f1 if result else 0.0,
        "accuracy": result.accuracy if result else 0.0,
        "ai_recall": result.ai_recall if result else 0.0,
    }
    return traj, stats


def _sparkline(label, values, lo=0.0, hi=1.0):
    bars = " ▁▂▃▄▅▆▇█"
    n = len(bars) - 1
    span = hi - lo or 1.0
    line = "".join(bars[min(n, int((v - lo) / span * n))] for v in values)
    print(f"  {label}: {line}")
    print(f"    min={min(values):.3f}  max={max(values):.3f}  final={values[-1]:.3f}")


def train(task: str = "easy") -> None:
    cfg = TASK_CONFIGS[task]
    print("=" * 65)
    print(f"  AI Content Detector — REINFORCE  [{task.upper()}]")
    print("=" * 65)
    print(f"  Domain   : {cfg['hc3_subset']}")
    print(f"  Episodes : {NUM_EPISODES}  |  ep_length: {cfg['episode_length']}")
    print(f"  Task     : {cfg['description']}")
    print()

    env = AIContentEnv.from_task(task=task, seed=SEED)
    policy = LinearPolicy(FEATURE_DIM, NUM_ACTIONS, seed=SEED)
    baseline, alpha = 0.0, 0.05
    reward_hist, f1_hist = [], []
    t0 = time.time()

    for ep in range(1, NUM_EPISODES + 1):
        traj, stats = run_episode(env, policy, greedy=False)
        returns = compute_returns([t[2] for t in traj], GAMMA)

        baseline = (1 - alpha) * baseline + alpha * stats["reward"]
        reward_hist.append(stats["reward"])
        f1_hist.append(stats["f1"])

        for (feat, act, _, probs), G in zip(traj, returns):
            policy.update(feat, act, G - baseline, probs,
                          LEARNING_RATE, MOMENTUM, ENTROPY_COEF)

        if ep % PRINT_EVERY == 0:
            rr = reward_hist[-PRINT_EVERY:]
            rf = f1_hist[-PRINT_EVERY:]
            print(
                f"  Ep {ep:>4} | avg_r {sum(rr)/len(rr):+.1f} | "
                f"avg_F1 {sum(rf)/len(rf):.3f} | "
                f"baseline {baseline:+.1f} | "
                f"{time.time()-t0:.0f}s"
            )

        if ep % EVAL_EVERY == 0:
            _, es = run_episode(env, policy, greedy=True)
            print(
                f"  ── EVAL ──  reward {es['reward']:+.1f} | "
                f"F1 {es['f1']:.3f} | acc {es['accuracy']:.3f} | "
                f"ai_recall {es['ai_recall']:.3f}\n"
            )

    print("=" * 65)
    _, final = run_episode(env, policy, greedy=True)
    print(f"  Final greedy | F1 {final['f1']:.4f} | acc {final['accuracy']:.4f} | "
          f"ai_recall {final['ai_recall']:.4f}")
    window = 25
    smoothed = [sum(f1_hist[max(0,i-window):i+1])/min(i+1,window) for i in range(len(f1_hist))]
    _sparkline(f"F1 learning curve [{task}]", smoothed[::10])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["easy", "medium", "hard"], default="easy")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    tasks = ["easy", "medium", "hard"] if args.all else [args.task]
    for t in tasks:
        train(t)
