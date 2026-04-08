#!/usr/bin/env python3
"""
Inference script: LLM agent for AI Content Detection.

Uses the OpenAI-compatible client to classify text samples across all three
difficulty tasks (easy / medium / hard) and reports per-task scores.

Required environment variables:
    API_BASE_URL   — OpenAI-compatible API base URL
    MODEL_NAME     — Model identifier (e.g. "gpt-4o-mini", "meta-llama/Llama-3-8b")
    HF_TOKEN       — Hugging Face token (if API_BASE_URL points to HF Inference)

Optional:
    OPENAI_API_KEY — Explicit API key (defaults to HF_TOKEN)
    FRAUD_SEED     — Integer seed (default: 42)
    VERBOSE        — "1" to print every sample decision

Runtime: ~6-14 minutes for 300 total LLM calls (50+100+150 samples).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

API_BASE_URL: str | None = os.environ.get("API_BASE_URL")
MODEL_NAME: str = os.environ.get("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN: str | None = os.environ.get("HF_TOKEN")
# Fall back to HF_TOKEN when OPENAI_API_KEY is not set (as documented above)
API_KEY: str | None = os.environ.get("OPENAI_API_KEY") or HF_TOKEN
SEED: int = int(os.environ.get("FRAUD_SEED", "42"))
VERBOSE: bool = os.environ.get("VERBOSE", "0") == "1"


# ---------------------------------------------------------------------------
# OpenAI client (required by hackathon)
# ---------------------------------------------------------------------------

try:
    from openai import OpenAI
except ImportError:
    raise ImportError("openai package required. Run: pip install openai")

_llm: "OpenAI | None" = None


def _get_llm() -> "OpenAI":
    """Lazy-initialise the OpenAI client so missing keys fail at call time, not import time."""
    global _llm
    if _llm is None:
        if not API_KEY:
            raise RuntimeError(
                "No API key found. Set OPENAI_API_KEY or HF_TOKEN before running inference."
            )
        _kwargs: dict = {"api_key": API_KEY}
        if API_BASE_URL:
            _kwargs["base_url"] = API_BASE_URL
        _llm = OpenAI(**_kwargs)
    return _llm

# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an academic integrity and content authenticity system.

Your task: classify a text sample into exactly one of three categories:

• human        — Written entirely by a human. Has a personal voice, natural imperfections,
                 contractions (don't, I'm, can't), "I/me/my", informal expressions,
                 varied sentence lengths, anecdotes, or colloquialisms.

• ai-assisted  — Partially AI-written or AI-polished. Shows a mix: some personal elements
                 alongside unusually formal structure. May start conversational and shift
                 to formal/structured writing mid-text.

• ai-generated — Fully produced by an LLM. Markers include: formal transitions
                 (Furthermore, In conclusion, It is important to note), no contractions,
                 unnaturally consistent sentence length, excessive hedging language,
                 bullet-point structure, comprehensive but impersonal coverage.

Respond with EXACTLY ONE WORD — nothing else:
  human
  ai-assisted
  ai-generated"""

IMAGE_SYSTEM_PROMPT = """You are an AI-generated image detection system.

You will be given a set of visual analysis signals extracted from an image.
Each signal is a score in [0.0, 1.0] where HIGHER means MORE AI-like.

Key indicators of AI-generated images:
• High color uniformity   — unnaturally smooth, gradient-free backgrounds
• High saturation         — oversaturated colors, "too vivid" palette
• High noise absence      — no camera sensor noise or film grain
• High edge sharpness     — perfectly crisp global edges everywhere
• High face symmetry      — unnaturally symmetric faces
• High compression absence— no JPEG artifacts (AI images lack camera compression history)
• High channel correlation — RGB channels move together (uniform color grading)
• Square aspect ratio     — AI models commonly output 1:1 or fixed ratios

Indicators of REAL photographs:
• Low color uniformity    — varied, complex color distribution
• Visible noise           — camera sensor noise in uniform areas
• Natural edge variation  — some soft, some sharp edges
• Face asymmetry          — slight asymmetry in natural faces
• JPEG artifacts present  — from original camera capture
• Varied aspect ratios

AI-ASSISTED images (inpainting, upscaling, style transfer) show MIXED signals.

Respond with EXACTLY ONE WORD — nothing else:
  human
  ai-assisted
  ai-generated"""

VIDEO_SYSTEM_PROMPT = """You are an AI-generated video detection system.

You will be given temporal analysis signals extracted from a video clip.
Each signal is a score in [0.0, 1.0] where HIGHER means MORE AI-like.

Key indicators of AI-generated video:
• High temporal smoothness  — motion is unnaturally smooth, no camera jitter
• High background stability — background pixels barely change between frames
• High sharpness uniformity — every frame is perfectly sharp (no focus variation)
• High color consistency    — colors are identically graded across all frames
• High flicker absence      — zero brightness variation (AI has no sensor noise)
• Short clip duration       — current AI video models top out at ~4-8 seconds

Indicators of REAL camera footage:
• Natural frame-to-frame jitter  — camera shake, handheld motion
• Background flicker             — lighting changes, wind movement
• Focus variation                — zoom or depth-of-field changes
• Brightness variation           — natural exposure response
• MPEG blocking artifacts        — from video compression

DEEPFAKE / AI-ASSISTED video shows MIXED signals: face area is suspiciously smooth
while body and background retain real-video statistics.

Respond with EXACTLY ONE WORD — nothing else:
  human
  ai-assisted
  ai-generated"""


def llm_decide(human_readable: str, system_prompt: str = SYSTEM_PROMPT) -> int:
    """
    Ask the LLM to classify a sample.

    Returns:
        0 = accept (human), 1 = flag (ai-assisted), 2 = reject (ai-generated)
    """
    try:
        response = _get_llm().chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": human_readable},
            ],
            max_tokens=10,
            temperature=0.0,
        )
        text = response.choices[0].message.content.strip().lower()
    except Exception as exc:
        print(f"    [LLM error: {exc}] — defaulting to flag")
        return 1

    if "ai-generated" in text or "ai_generated" in text or "generated" in text:
        return 2
    if "ai-assisted" in text or "ai_assisted" in text or "assisted" in text:
        return 1
    return 0  # human


# ---------------------------------------------------------------------------
# Run one task episode
# ---------------------------------------------------------------------------

def run_task(task: str) -> dict:
    from server.ai_content_detector_env_environment import AIContentDetectorEnvironment
    from models import ContentDetectorAction

    print(f"\n{'─' * 65}")
    print(f"  Task: {task.upper()}")
    from dataset import TASK_CONFIGS
    print(f"  {TASK_CONFIGS[task]['description']}")
    print(f"{'─' * 65}")

    env = AIContentDetectorEnvironment(task=task, seed=SEED)
    obs = env.reset(seed=SEED)

    print(f"[START] task={task}", flush=True)

    step = 0
    t0 = time.time()
    last_obs = obs

    while not obs.done:
        step += 1
        decision = llm_decide(obs.human_readable)
        obs = env.step(ContentDetectorAction(decision=decision))
        last_obs = obs

        print(f"[STEP] step={step} reward={obs.reward:.4f}", flush=True)

        if VERBOSE or step % 25 == 0:
            action_name = ["accept", "flag  ", "reject"][decision]
            result = obs.last_action_result or "?"
            print(
                f"  Step {step:>3} | {action_name} | {result:<30} | "
                f"F1: {obs.episode_f1:.3f} | reward: {obs.reward:+.1f}"
            )

    elapsed = time.time() - t0
    score = last_obs.metadata.get("task_score") or last_obs.episode_f1

    print(f"[END] task={task} score={score:.4f} steps={step}", flush=True)

    print(f"\n  ── Results for task '{task}' ──")
    print(f"    Score (0–1)        : {score:.4f}")
    print(f"    Macro F1           : {last_obs.episode_f1:.4f}")
    print(f"    Accuracy           : {last_obs.episode_accuracy:.4f}")
    print(f"    AI Recall          : {last_obs.episode_ai_recall:.4f}")
    print(f"    AI samples caught  : {last_obs.ai_caught}")
    print(f"    False accusations  : {last_obs.false_accusations}")
    print(f"    Steps              : {step}")
    print(f"    Elapsed            : {elapsed:.1f}s")

    report = last_obs.metadata
    if "f1_human" in report:
        print(
            f"    F1 breakdown       : "
            f"human={report['f1_human']:.3f} | "
            f"ai_assisted={report['f1_ai_assisted']:.3f} | "
            f"ai_generated={report['f1_ai_generated']:.3f}"
        )

    return {
        "task": task,
        "score": score,
        "macro_f1": last_obs.episode_f1,
        "accuracy": last_obs.episode_accuracy,
        "ai_recall": last_obs.episode_ai_recall,
        "ai_caught": last_obs.ai_caught,
        "false_accusations": last_obs.false_accusations,
        "steps": step,
        "elapsed_s": round(elapsed, 1),
    }


def run_image_task(task: str) -> dict:
    from server.image_environment import AIImageDetectorEnvironment
    from models import ContentDetectorAction

    print(f"\n{'─' * 65}")
    print(f"  Image Task: {task.upper()}")
    from image_dataset import IMAGE_TASK_CONFIGS
    print(f"  {IMAGE_TASK_CONFIGS[task]['description']}")
    print(f"{'─' * 65}")

    env = AIImageDetectorEnvironment(task=task, seed=SEED)
    obs = env.reset(seed=SEED)

    print(f"[START] task=image_{task}", flush=True)

    step = 0
    t0 = time.time()
    last_obs = obs

    while not obs.done:
        step += 1
        decision = llm_decide(obs.human_readable, system_prompt=IMAGE_SYSTEM_PROMPT)
        obs = env.step(ContentDetectorAction(decision=decision))
        last_obs = obs

        print(f"[STEP] step={step} reward={obs.reward:.4f}", flush=True)

        if VERBOSE or step % 25 == 0:
            action_name = ["accept", "flag  ", "reject"][decision]
            result = obs.last_action_result or "?"
            print(
                f"  Step {step:>3} | {action_name} | {result:<30} | "
                f"F1: {obs.episode_f1:.3f} | reward: {obs.reward:+.1f}"
            )

    elapsed = time.time() - t0
    score = last_obs.metadata.get("task_score") or last_obs.episode_f1

    print(f"[END] task=image_{task} score={score:.4f} steps={step}", flush=True)

    print(f"\n  ── Image results for task '{task}' ──")
    print(f"    Score (0–1)   : {score:.4f}")
    print(f"    Macro F1      : {last_obs.episode_f1:.4f}")
    print(f"    Accuracy      : {last_obs.episode_accuracy:.4f}")
    print(f"    AI Recall     : {last_obs.episode_ai_recall:.4f}")
    print(f"    Elapsed       : {elapsed:.1f}s")

    return {
        "task": f"image_{task}",
        "score": score,
        "macro_f1": last_obs.episode_f1,
        "accuracy": last_obs.episode_accuracy,
        "ai_recall": last_obs.episode_ai_recall,
        "ai_caught": last_obs.ai_caught,
        "false_accusations": last_obs.false_accusations,
        "steps": step,
        "elapsed_s": round(elapsed, 1),
    }


def run_video_task(task: str) -> dict:
    from server.video_environment import AIVideoDetectorEnvironment
    from models import ContentDetectorAction

    print(f"\n{'─' * 65}")
    print(f"  Video Task: {task.upper()}")
    from video_dataset import VIDEO_TASK_CONFIGS
    print(f"  {VIDEO_TASK_CONFIGS[task]['description']}")
    print(f"{'─' * 65}")

    env = AIVideoDetectorEnvironment(task=task, seed=SEED)
    obs = env.reset(seed=SEED)

    print(f"[START] task=video_{task}", flush=True)

    step = 0
    t0 = time.time()
    last_obs = obs

    while not obs.done:
        step += 1
        decision = llm_decide(obs.human_readable, system_prompt=VIDEO_SYSTEM_PROMPT)
        obs = env.step(ContentDetectorAction(decision=decision))
        last_obs = obs

        print(f"[STEP] step={step} reward={obs.reward:.4f}", flush=True)

        if VERBOSE or step % 25 == 0:
            action_name = ["accept", "flag  ", "reject"][decision]
            result = obs.last_action_result or "?"
            print(
                f"  Step {step:>3} | {action_name} | {result:<30} | "
                f"F1: {obs.episode_f1:.3f} | reward: {obs.reward:+.1f}"
            )

    elapsed = time.time() - t0
    score = last_obs.metadata.get("task_score") or last_obs.episode_f1

    print(f"[END] task=video_{task} score={score:.4f} steps={step}", flush=True)

    print(f"\n  ── Video results for task '{task}' ──")
    print(f"    Score (0–1)   : {score:.4f}")
    print(f"    Macro F1      : {last_obs.episode_f1:.4f}")
    print(f"    Accuracy      : {last_obs.episode_accuracy:.4f}")
    print(f"    AI Recall     : {last_obs.episode_ai_recall:.4f}")
    print(f"    Elapsed       : {elapsed:.1f}s")

    return {
        "task": f"video_{task}",
        "score": score,
        "macro_f1": last_obs.episode_f1,
        "accuracy": last_obs.episode_accuracy,
        "ai_recall": last_obs.episode_ai_recall,
        "ai_caught": last_obs.ai_caught,
        "false_accusations": last_obs.false_accusations,
        "steps": step,
        "elapsed_s": round(elapsed, 1),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--modality",
        choices=["text", "image", "video", "all"],
        default="all",
        help="Which modality to evaluate (default: all)",
    )
    args, _ = parser.parse_known_args()

    print("=" * 65)
    print("  AI Content Detector — LLM Inference")
    print("=" * 65)
    print(f"  Model    : {MODEL_NAME}")
    print(f"  API URL  : {API_BASE_URL or 'default (OpenAI)'}")
    print(f"  Seed     : {SEED}")
    print(f"  Modality : {args.modality}")
    print()

    t_total = time.time()
    results: list[dict] = []

    if args.modality in ("text", "all"):
        for task in ["easy", "medium", "hard"]:
            results.append(run_task(task))

    if args.modality in ("image", "all"):
        for task in ["easy", "medium", "hard"]:
            results.append(run_image_task(task))

    if args.modality in ("video", "all"):
        for task in ["easy", "medium", "hard"]:
            results.append(run_video_task(task))

    print(f"\n{'=' * 65}")
    print("  FINAL SCORES")
    print(f"{'=' * 65}")

    scores = []
    for r in results:
        print(
            f"  {r['task']:>12} | score={r['score']:.4f} | "
            f"F1={r['macro_f1']:.4f} | "
            f"acc={r['accuracy']:.4f} | "
            f"ai_recall={r['ai_recall']:.4f}"
        )
        scores.append(r["score"])

    overall = sum(scores) / len(scores)
    total_elapsed = time.time() - t_total

    print(f"{'─' * 65}")
    print(f"  Overall score : {overall:.4f}  (avg of {len(scores)} tasks)")
    print(f"  Total time    : {total_elapsed / 60:.1f} min")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    main()
