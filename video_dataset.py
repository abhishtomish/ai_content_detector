"""
Dataset loader for AI-generated video detection.

Sources:
  Real videos    — loaded via imageio from HuggingFace video datasets or local files
  AI videos      — deepfake / AI-generation datasets (Wyncept/deepfake-and-real-videos)
  AI-assisted    — Feature-level blend: 40% real + 60% AI features with noise

Three-class label scheme:
    0 — human       : Real video recorded by a camera
    1 — ai_assisted : Partially AI-edited (deepfake face swap, AI upscaling, inpainting)
    2 — ai_generated: Fully AI-generated video (Sora, RunwayML, Stable Video Diffusion)

Three difficulty tasks:
    easy   → face-swap deepfakes vs real, clear temporal glitches, all signals visible
    medium → scene generation, face-presence and compression signals hidden
    hard   → short SOTA generated clips, most temporal signals hidden

Feature vector (10 floats, higher = more AI-like):
    0  temporal_smoothness   — too-smooth frame-to-frame motion (AI = no jitter)
    1  background_stability  — background pixel stability over time (AI = static)
    2  sharpness_uniformity  — global sharpness unchanging (AI = always in focus)
    3  color_consistency     — per-frame color means nearly constant (AI = stable)
    4  flicker_absence       — no brightness variation (AI = zero camera noise)
    5  compression_absence   — no MPEG blocking artifacts in frames (AI = smooth blocks)
    6  temporal_color_drift  — no overall color shift from first to last frame (AI)
    7  resolution_consistency— sharpness consistent first-to-last frame (AI)
    8  face_fraction         — high proportion of skin-tone frames (deepfake focus)
    9  clip_brevity          — short clip duration (AI models top out at ~8 s)

Masked features per task:
    easy  : [] — all 10 visible
    medium: [5, 8] — compression absence and face fraction hidden
    hard  : [1, 5, 6, 7, 8] — most stability signals hidden
"""

from __future__ import annotations

import math
import random
import colorsys
from dataclasses import dataclass
from typing import Optional

try:
    from PIL import Image, ImageFilter
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False
    Image = None
    ImageFilter = None

# ---------------------------------------------------------------------------
# Task configurations
# ---------------------------------------------------------------------------

VIDEO_TASK_CONFIGS: dict[str, dict] = {
    "easy": {
        "domain": "deepfake_faces",
        "episode_length": 50,
        "masked_features": [],
        "description": (
            "Face-swap deepfakes vs real face videos. "
            "Temporal glitches visible — all 10 signals available."
        ),
    },
    "medium": {
        "domain": "ai_scene_generation",
        "episode_length": 100,
        "masked_features": [5, 8],
        "description": (
            "AI-generated scene videos vs real footage. "
            "Compression and face-fraction signals hidden."
        ),
    },
    "hard": {
        "domain": "sota_generation",
        "episode_length": 150,
        "masked_features": [1, 5, 6, 7, 8],
        "description": (
            "SOTA AI video (Sora/RunwayML style) vs real. "
            "Most stability signals hidden — only temporal flow + clip length remain."
        ),
    },
}

LABEL_HUMAN = 0
LABEL_AI_ASSISTED = 1
LABEL_AI_GENERATED = 2

_VIDEO_FEATURE_NAMES = [
    ("Temporal smoothness",    "high = too-smooth motion = AI"),
    ("Background stability",   "high = static background = AI"),
    ("Sharpness uniformity",   "high = always sharp = AI"),
    ("Color consistency",      "high = stable colors = AI"),
    ("Flicker absence",        "high = no brightness noise = AI"),
    ("Compression absence",    "high = no MPEG blocking = AI"),
    ("Temporal color drift",   "high = no color shift = AI"),
    ("Resolution consistency", "high = focus unchanging = AI"),
    ("Face fraction",          "high = face-heavy content (deepfake indicator)"),
    ("Clip brevity",           "high = short clip = AI (current models < 8 s)"),
]

# Frame budget: extract at most this many frames for feature computation
_MAX_FRAMES = 32


# ---------------------------------------------------------------------------
# VideoSample dataclass
# ---------------------------------------------------------------------------

@dataclass
class VideoSample:
    """One video sample — temporal features pre-extracted at load time."""

    features: list[float]   # 10 floats in [0, 1]
    label: int              # 0=human, 1=ai_assisted, 2=ai_generated
    domain: str
    description: str        # brief metadata (fps, frame count, source, etc.)

    def to_feature_vector(self, task: str = "easy") -> list[float]:
        cfg = VIDEO_TASK_CONFIGS.get(task, VIDEO_TASK_CONFIGS["easy"])
        feats = list(self.features)
        for idx in cfg["masked_features"]:
            feats[idx] = 0.5
        return feats

    def to_human_readable(self, task: str = "easy") -> str:
        cfg = VIDEO_TASK_CONFIGS[task]
        masked = set(cfg["masked_features"])
        feats = self.to_feature_vector(task)

        lines = [
            f"[VIDEO AUTHENTICITY CHECK — {task.upper()} TASK]",
            f"Domain   : {self.domain}",
            f"Metadata : {self.description}",
            "",
            "Temporal Analysis Signals:",
        ]

        for i, (name, hint) in enumerate(_VIDEO_FEATURE_NAMES):
            if i in masked:
                lines.append(f"  {name:<28} : [hidden for this task]")
            else:
                v = feats[i]
                bar = "█" * int(v * 10) + "░" * (10 - int(v * 10))
                lines.append(f"  {name:<28} : {v:.2f} {bar}  ({hint})")

        lines += [
            "",
            "Classification guide:",
            "  human       — Real camera footage: natural jitter, brightness flicker,",
            "                 varying focus, MPEG compression artifacts, gradual color drift.",
            "  ai-assisted — Deepfake or AI-upscaled: face area seamless but body/background",
            "                 shows real-video statistics; mixed temporal signals.",
            "  ai-generated— Fully AI video: too-smooth motion, static background, always sharp,",
            "                 no flicker, no compression blocks, short duration.",
            "",
            "Classify as EXACTLY ONE of: human / ai-assisted / ai-generated",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pure-PIL temporal feature extraction
# ---------------------------------------------------------------------------

def _clamp(v: float) -> float:
    return max(0.0, min(1.0, v))


def _mean(lst: list) -> float:
    return sum(lst) / len(lst) if lst else 0.0


def _std(lst: list) -> float:
    if not lst:
        return 0.0
    m = _mean(lst)
    return math.sqrt(sum((x - m) ** 2 for x in lst) / len(lst))


def _extract_video_features(frames: list) -> list[float]:
    """
    Compute 10 temporal features from a list of PIL Image frames.
    All values in [0.0, 1.0] — higher = more AI-like.
    """
    if not _PIL_AVAILABLE or not frames:
        return [0.5] * 10

    n = len(frames)
    # Downscale for speed
    std = [f.convert("RGB").resize((64, 64)) for f in frames]

    def pxlist(f):
        return list(f.getdata())  # list of (R, G, B)

    def brightness(f):
        px = pxlist(f)
        return _mean([(p[0] + p[1] + p[2]) / 3.0 for p in px])

    def frame_diff(fa, fb):
        pa, pb = pxlist(fa), pxlist(fb)
        return _mean([
            abs(int(pa[i][c]) - int(pb[i][c]))
            for i in range(0, len(pa), 4) for c in range(3)
        ]) / 255.0

    # Consecutive frame differences
    diffs = [frame_diff(std[i], std[i + 1]) for i in range(n - 1)]
    diff_mean = _mean(diffs) if diffs else 0.0

    # Feature 0: temporal_smoothness — very small diffs = AI
    f0 = _clamp(1.0 - diff_mean / 0.15)

    # Feature 1: background_stability — corner 8×8 patch stable = AI
    corner_bright = []
    for f in std:
        px = pxlist(f)
        patch = [px[y * 64 + x] for y in range(8) for x in range(8)]
        corner_bright.append(_mean([(p[0] + p[1] + p[2]) / 3.0 for p in patch]))
    f1 = _clamp(1.0 - _std(corner_bright) / 15.0)

    # Feature 2: sharpness_uniformity — edge detection consistent = AI
    edge_means = []
    for f in std[::max(1, n // 6)]:
        gray = f.convert("L")
        edges = gray.filter(ImageFilter.FIND_EDGES)
        edge_means.append(_mean(list(edges.getdata())))
    sharp_std = _std(edge_means)
    f2 = _clamp(1.0 - sharp_std / 10.0)

    # Feature 3: color_consistency — per-frame color mean stable = AI
    color_means = []
    for f in std[::max(1, n // 8)]:
        px = pxlist(f)
        color_means.append(_mean([(p[0] + p[1] + p[2]) / 3.0 for p in px]))
    f3 = _clamp(1.0 - _std(color_means) / 20.0)

    # Feature 4: flicker_absence — low brightness variance = AI
    brightnesses = [brightness(f) for f in std]
    f4 = _clamp(1.0 - _std(brightnesses) / 25.0)

    # Feature 5: compression_absence — uniform 8×8 DCT-like blocks = AI
    mid = std[n // 2]
    mid_gray = list(mid.convert("L").getdata())
    block_means = [
        _mean([mid_gray[(by + dy) * 64 + (bx + dx)] for dy in range(8) for dx in range(8)])
        for by in range(0, 64, 8) for bx in range(0, 64, 8)
    ]
    f5 = _clamp(1.0 - _std(block_means) / 20.0)

    # Feature 6: temporal_color_drift — low drift first→last frame = AI
    if n >= 2:
        pa = pxlist(std[0])
        pb = pxlist(std[-1])
        drift = _mean([
            abs(int(pa[i][c]) - int(pb[i][c]))
            for i in range(0, len(pa), 8) for c in range(3)
        ]) / 255.0
        f6 = _clamp(1.0 - drift / 0.3)
    else:
        f6 = 0.5

    # Feature 7: resolution_consistency — low sharpness variance first→last = AI
    f7 = _clamp(1.0 - sharp_std / 8.0) if edge_means else 0.5

    # Feature 8: face_fraction — skin-tone frames (deepfake indicator)
    skin_frames = 0
    sample_stride = max(1, n // 10)
    sampled = std[::sample_stride]
    for f in sampled:
        px = pxlist(f)
        skin = sum(
            1 for p in px[::4]
            if 0.0 <= colorsys.rgb_to_hsv(p[0] / 255, p[1] / 255, p[2] / 255)[0] <= 0.12
            and 0.2 <= colorsys.rgb_to_hsv(p[0] / 255, p[1] / 255, p[2] / 255)[1] <= 0.7
            and colorsys.rgb_to_hsv(p[0] / 255, p[1] / 255, p[2] / 255)[2] > 0.3
        )
        if skin / max(len(px) // 4, 1) > 0.10:
            skin_frames += 1
    f8 = _clamp(skin_frames / max(len(sampled), 1))

    # Feature 9: clip_brevity — short clip = AI (current models ≤ 8 s ≈ 200 frames)
    f9 = _clamp(1.0 - n / 250.0)

    return [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9]


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_video_samples(
    task: str,
    seed: int = 42,
    max_per_class: int = 100,
) -> list[VideoSample]:
    """
    Load video samples for the given task.
    Tries to load via imageio from HuggingFace; falls back to hardcoded feature vectors.
    """
    cfg = VIDEO_TASK_CONFIGS[task]
    domain = cfg["domain"]

    try:
        import imageio  # type: ignore[import]
        from datasets import load_dataset  # type: ignore[import]
        return _load_hf_video_samples(domain, seed=seed, max_per_class=max_per_class)
    except Exception as exc:
        print(f"  [video_dataset] Video load failed ({exc}), using fallback.")
        return _fallback_video_samples(domain, seed=seed)


def _load_hf_video_samples(
    domain: str,
    seed: int,
    max_per_class: int,
) -> list[VideoSample]:
    import imageio  # type: ignore[import]
    from datasets import load_dataset  # type: ignore[import]

    rng = random.Random(seed)
    real_samples: list[VideoSample] = []
    ai_samples: list[VideoSample] = []

    def _video_path_to_sample(path: str, label: int, desc: str) -> VideoSample | None:
        try:
            reader = imageio.get_reader(path)
            raw_frames = []
            for i, frame in enumerate(reader):
                if i >= _MAX_FRAMES:
                    break
                raw_frames.append(Image.fromarray(frame))
            reader.close()
            if not raw_frames:
                return None
            feats = _extract_video_features(raw_frames)
            meta = f"{len(raw_frames)} frames, {desc}"
            return VideoSample(features=feats, label=label, domain=domain, description=meta)
        except Exception:
            return None

    # Try loading from deepfake detection dataset
    try:
        ds = load_dataset("Wyncept/deepfake-and-real-videos", split="train", streaming=True)
        for i, row in enumerate(ds):
            if len(real_samples) >= max_per_class and len(ai_samples) >= max_per_class:
                break
            if i > max_per_class * 5:
                break
            label_str = str(row.get("label", row.get("class", ""))).lower()
            video_path = row.get("video_path") or row.get("path") or row.get("file")
            if not video_path:
                continue
            if "real" in label_str and len(real_samples) < max_per_class:
                s = _video_path_to_sample(video_path, LABEL_HUMAN, "real video")
                if s:
                    real_samples.append(s)
            elif "fake" in label_str or "ai" in label_str:
                if len(ai_samples) < max_per_class:
                    s = _video_path_to_sample(video_path, LABEL_AI_GENERATED, "deepfake/AI video")
                    if s:
                        ai_samples.append(s)
    except Exception as e:
        print(f"    [video_dataset] HF video dataset failed: {e}")

    if len(real_samples) < 5 or len(ai_samples) < 5:
        print("  [video_dataset] Insufficient video data, using fallback.")
        return _fallback_video_samples(domain, seed=seed)

    # Synthesize AI-assisted
    mixed: list[VideoSample] = []
    for _ in range(min(len(real_samples), len(ai_samples), max_per_class)):
        r = rng.choice(real_samples)
        a = rng.choice(ai_samples)
        feats = [
            _clamp(r.features[i] * 0.4 + a.features[i] * 0.6 + rng.gauss(0, 0.04))
            for i in range(10)
        ]
        mixed.append(VideoSample(
            features=feats, label=LABEL_AI_ASSISTED, domain=domain,
            description="Partially AI-edited video (deepfake face swap or AI upscaling)",
        ))

    n = min(len(real_samples), len(ai_samples), len(mixed), max_per_class)
    all_samples = real_samples[:n] + ai_samples[:n] + mixed[:n]
    rng.shuffle(all_samples)
    print(f"  [video_dataset] Loaded {n} × 3 = {len(all_samples)} video samples for '{domain}'")
    return all_samples


# ---------------------------------------------------------------------------
# Hardcoded fallback temporal feature vectors
# ---------------------------------------------------------------------------

# Real videos: natural motion, noise, drift
_FALLBACK_REAL_VIDEO = [
    [0.28, 0.35, 0.50, 0.42, 0.30, 0.38, 0.40, 0.52, 0.60, 0.22],
    [0.32, 0.42, 0.45, 0.38, 0.28, 0.42, 0.35, 0.48, 0.55, 0.18],
    [0.22, 0.28, 0.55, 0.45, 0.35, 0.30, 0.45, 0.55, 0.65, 0.25],
    [0.35, 0.38, 0.48, 0.40, 0.32, 0.35, 0.42, 0.50, 0.50, 0.20],
    [0.25, 0.32, 0.52, 0.48, 0.25, 0.40, 0.38, 0.45, 0.58, 0.28],
    [0.30, 0.45, 0.42, 0.35, 0.38, 0.28, 0.50, 0.58, 0.48, 0.15],
    [0.38, 0.30, 0.58, 0.42, 0.30, 0.45, 0.32, 0.42, 0.70, 0.30],
    [0.20, 0.40, 0.48, 0.50, 0.22, 0.32, 0.48, 0.60, 0.45, 0.22],
]

# AI-generated videos: smooth, stable, sharp
_FALLBACK_AI_VIDEO = [
    [0.88, 0.85, 0.82, 0.88, 0.85, 0.82, 0.90, 0.85, 0.72, 0.78],
    [0.82, 0.88, 0.85, 0.82, 0.88, 0.85, 0.85, 0.88, 0.68, 0.82],
    [0.85, 0.82, 0.88, 0.85, 0.82, 0.88, 0.88, 0.82, 0.75, 0.80],
    [0.90, 0.80, 0.80, 0.90, 0.80, 0.80, 0.82, 0.90, 0.65, 0.85],
    [0.80, 0.90, 0.85, 0.80, 0.90, 0.85, 0.92, 0.80, 0.70, 0.75],
    [0.85, 0.85, 0.90, 0.85, 0.85, 0.90, 0.85, 0.85, 0.78, 0.88],
    [0.88, 0.78, 0.82, 0.88, 0.78, 0.82, 0.88, 0.92, 0.62, 0.82],
    [0.82, 0.92, 0.88, 0.82, 0.92, 0.78, 0.80, 0.88, 0.80, 0.78],
]


def _fallback_video_samples(domain: str, seed: int = 42) -> list[VideoSample]:
    rng = random.Random(seed)
    samples: list[VideoSample] = []

    for real_f, ai_f in zip(_FALLBACK_REAL_VIDEO, _FALLBACK_AI_VIDEO):
        samples.append(VideoSample(
            features=[_clamp(v + rng.gauss(0, 0.02)) for v in real_f],
            label=LABEL_HUMAN, domain=domain,
            description="Real camera footage (fallback sample)",
        ))
        samples.append(VideoSample(
            features=[_clamp(v + rng.gauss(0, 0.02)) for v in ai_f],
            label=LABEL_AI_GENERATED, domain=domain,
            description="AI-generated video (fallback sample)",
        ))
        mixed = [
            _clamp(real_f[i] * 0.4 + ai_f[i] * 0.6 + rng.gauss(0, 0.04))
            for i in range(10)
        ]
        samples.append(VideoSample(
            features=mixed, label=LABEL_AI_ASSISTED, domain=domain,
            description="Partially AI-edited video (fallback sample)",
        ))

    rng.shuffle(samples)
    print(f"  [video_fallback] Loaded {len(samples)} hardcoded video samples for domain '{domain}'.")
    return samples


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------

class VideoSampleSampler:
    """Episode sampler — identical interface to ImageSampleSampler."""

    def __init__(
        self,
        samples: list[VideoSample],
        episode_length: int = 50,
        seed: int | None = None,
    ) -> None:
        self._all = samples
        self._episode_length = episode_length
        self._rng = random.Random(seed)
        self._episode: list[VideoSample] = []
        self._idx = 0
        self._by_label: dict[int, list[VideoSample]] = {0: [], 1: [], 2: []}
        for s in samples:
            self._by_label[s.label].append(s)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = random.Random(seed)
        n_per = max(1, self._episode_length // 3)
        episode: list[VideoSample] = []
        for pool in self._by_label.values():
            if pool:
                episode.extend(self._rng.choices(pool, k=n_per))
        while len(episode) < self._episode_length:
            episode.append(self._rng.choice(self._all))
        self._rng.shuffle(episode)
        self._episode = episode[: self._episode_length]
        self._idx = 0

    def next(self) -> Optional[VideoSample]:
        if self._idx >= len(self._episode):
            return None
        s = self._episode[self._idx]
        self._idx += 1
        return s

    @property
    def done(self) -> bool:
        return self._idx >= len(self._episode)
