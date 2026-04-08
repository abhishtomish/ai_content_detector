"""
Dataset loader for AI-generated image detection.

Sources:
  Real images  — frgfm/imagenette on HuggingFace (no auth required)
  AI images    — poloclub/diffusiondb "2m_random_1k" on HuggingFace
  AI-assisted  — Feature-level blend: 40% real + 60% AI with small noise

Three-class label scheme:
    0 — human       : Real photograph from a camera
    1 — ai_assisted : Partially AI-generated (inpainting, upscaling, style transfer)
    2 — ai_generated: Fully AI-generated (GAN, diffusion model)

Three difficulty tasks:
    easy   → diffusion portraits, all 10 visual signals visible
    medium → landscape/object images, face + compression signals masked
    hard   → mixed subjects/crops, most spatial signals hidden

Feature vector (10 floats, higher = more AI-like):
    0  color_uniformity     — smooth, uniform color regions (AI backgrounds = too smooth)
    1  saturation_level     — oversaturation common in diffusion outputs
    2  noise_absence        — sensor noise in real photos; AI images are "too clean"
    3  edge_sharpness       — AI produces unnaturally crisp global edges
    4  brightness_uniformity— AI has consistent, perfectly even lighting
    5  histogram_entropy_inv— AI has peaked, unnatural pixel value distributions
    6  face_symmetry        — AI faces are more symmetric than real human faces
    7  compression_absence  — real cameras produce JPEG artifacts; AI images don't
    8  color_correlation    — AI color-grades channels together (high R-B correlation)
    9  aspect_ratio_ai      — AI commonly outputs square / fixed-ratio images

Masked features per task:
    easy  : [] — all 10 visible
    medium: [6, 7] — face symmetry and compression absence hidden
    hard  : [3, 4, 6, 7, 8] — most spatial signals hidden; only surface stats remain
"""

from __future__ import annotations

import io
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

IMAGE_TASK_CONFIGS: dict[str, dict] = {
    "easy": {
        "domain": "diffusion_portraits",
        "episode_length": 50,
        "masked_features": [],
        "description": (
            "Clear AI portrait/face images vs real photographs. "
            "All 10 visual signals visible — strong AI artifacts detectable."
        ),
    },
    "medium": {
        "domain": "diffusion_landscapes",
        "episode_length": 100,
        "masked_features": [6, 7],
        "description": (
            "Landscape and object images. Face-symmetry and compression-artifact "
            "signals hidden — subtler texture patterns remain."
        ),
    },
    "hard": {
        "domain": "diffusion_mixed",
        "episode_length": 150,
        "masked_features": [3, 4, 6, 7, 8],
        "description": (
            "Mixed subjects, partial crops. Most spatial signals hidden; "
            "only color statistics and histogram shape remain."
        ),
    },
}

LABEL_HUMAN = 0
LABEL_AI_ASSISTED = 1
LABEL_AI_GENERATED = 2

_FEATURE_NAMES = [
    ("Color uniformity",        "high = unnaturally smooth colors = AI"),
    ("Saturation level",        "high = oversaturated = AI"),
    ("Noise absence",           "high = no sensor noise = AI"),
    ("Edge sharpness",          "high = unnaturally crisp = AI"),
    ("Brightness uniformity",   "high = perfectly even lighting = AI"),
    ("Histogram entropy (inv)", "high = peaked distribution = AI"),
    ("Face symmetry",           "high = unnatural symmetry = AI"),
    ("Compression absence",     "high = no JPEG artifacts = AI"),
    ("Color channel corr",      "high = correlated channels = AI"),
    ("Aspect ratio match",      "high = matches AI output sizes"),
]


# ---------------------------------------------------------------------------
# ImageSample dataclass
# ---------------------------------------------------------------------------

@dataclass
class ImageSample:
    """One image sample — features pre-extracted at load time."""

    features: list[float]   # 10 floats in [0, 1]
    label: int              # 0=human, 1=ai_assisted, 2=ai_generated
    domain: str
    description: str        # brief metadata (size, prompt snippet, etc.)

    def to_feature_vector(self, task: str = "easy") -> list[float]:
        cfg = IMAGE_TASK_CONFIGS.get(task, IMAGE_TASK_CONFIGS["easy"])
        feats = list(self.features)
        for idx in cfg["masked_features"]:
            feats[idx] = 0.5
        return feats

    def to_human_readable(self, task: str = "easy") -> str:
        cfg = IMAGE_TASK_CONFIGS[task]
        masked = set(cfg["masked_features"])
        feats = self.to_feature_vector(task)

        lines = [
            f"[IMAGE AUTHENTICITY CHECK — {task.upper()} TASK]",
            f"Domain   : {self.domain}",
            f"Metadata : {self.description}",
            "",
            "Visual Analysis Signals:",
        ]

        for i, (name, hint) in enumerate(_FEATURE_NAMES):
            if i in masked:
                lines.append(f"  {name:<28} : [hidden for this task]")
            else:
                v = feats[i]
                bar = "█" * int(v * 10) + "░" * (10 - int(v * 10))
                lines.append(f"  {name:<28} : {v:.2f} {bar}  ({hint})")

        lines += [
            "",
            "Classification guide:",
            "  human       — Real photograph: visible sensor noise, natural color variation,",
            "                 slight face asymmetry, JPEG artifacts from camera, uneven lighting.",
            "  ai-assisted — Partially AI-edited: inpainting, upscaling, or style transfer.",
            "                 Mixed signals — some natural noise + unnaturally smooth regions.",
            "  ai-generated— Fully AI-generated: no sensor noise, oversaturated, symmetric",
            "                 faces, crisp edges, correlated channels, square aspect ratio.",
            "",
            "Classify as EXACTLY ONE of: human / ai-assisted / ai-generated",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pure-PIL feature extraction helpers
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


def _extract_image_features(img: "Image.Image") -> list[float]:
    """
    Compute 10 AI-detection features using pure PIL.
    All values in [0.0, 1.0] — higher = more AI-like.
    """
    if not _PIL_AVAILABLE:
        return [0.5] * 10

    orig_w, orig_h = img.size
    img_rgb = img.convert("RGB").resize((128, 128), Image.LANCZOS)
    w, h = img_rgb.size
    pixels = list(img_rgb.getdata())
    n = len(pixels)

    r_vals = [p[0] for p in pixels]
    g_vals = [p[1] for p in pixels]
    b_vals = [p[2] for p in pixels]

    # 0: color_uniformity — low pixel std = smooth colors = AI
    r_std = _std(r_vals); g_std = _std(g_vals); b_std = _std(b_vals)
    f0 = _clamp(1.0 - (r_std + g_std + b_std) / 3.0 / 75.0)

    # 1: saturation_level — oversaturated = AI
    sats = []
    for i in range(0, n, 4):
        _, s, _ = colorsys.rgb_to_hsv(
            pixels[i][0] / 255, pixels[i][1] / 255, pixels[i][2] / 255
        )
        sats.append(s)
    f1 = _clamp(_mean(sats) / 0.65)

    # 2: noise_absence — little high-frequency detail = AI
    blurred = img_rgb.filter(ImageFilter.GaussianBlur(2))
    blur_px = list(blurred.getdata())
    diffs = [
        abs(int(pixels[i][c]) - int(blur_px[i][c]))
        for i in range(0, n, 4)
        for c in range(3)
    ]
    f2 = _clamp(1.0 - _mean(diffs) / 12.0)

    # 3: edge_sharpness — crisp global edges = AI
    gray = img_rgb.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    f3 = _clamp(_mean(list(edges.getdata())) / 35.0)

    # 4: brightness_uniformity — low variance across brightness = AI
    brightness = [
        (r_vals[i] + g_vals[i] + b_vals[i]) / 3.0 for i in range(0, n, 4)
    ]
    f4 = _clamp(1.0 - _std(brightness) / 75.0)

    # 5: histogram_entropy (inverted) — peaked dist = low entropy = AI
    hist = [0] * 16
    for v in r_vals:
        hist[min(15, v // 16)] += 1
    total = len(r_vals)
    entropy = -sum(
        (c / total) * math.log2(c / total + 1e-9) for c in hist if c > 0
    )
    f5 = _clamp(1.0 - entropy / 4.0)  # log2(16) = 4.0

    # 6: face_symmetry — mirror left vs right half; low diff = symmetric = AI
    left = img_rgb.crop((0, 0, w // 2, h))
    right = img_rgb.crop((w // 2, 0, w, h))
    right_flip = right.transpose(Image.FLIP_LEFT_RIGHT)
    lp = list(left.getdata())
    rp = list(right_flip.getdata())
    sym_diff = _mean([
        abs(int(lp[i][c]) - int(rp[i][c]))
        for i in range(0, min(len(lp), len(rp)), 4)
        for c in range(3)
    ])
    f6 = _clamp(1.0 - sym_diff / 50.0)

    # 7: compression_absence — no JPEG round-trip diff = no original artifacts = AI
    buf = io.BytesIO()
    img_rgb.save(buf, format="JPEG", quality=50)
    buf.seek(0)
    comp_px = list(Image.open(buf).convert("RGB").getdata())
    comp_diff = _mean([
        abs(int(pixels[i][c]) - int(comp_px[i][c]))
        for i in range(0, n, 4)
        for c in range(3)
    ])
    f7 = _clamp(1.0 - comp_diff / 20.0)

    # 8: color_correlation — Pearson(R, B) → high = AI color grading
    r_m = _mean(r_vals); b_m = _mean(b_vals)
    r_c = [r_vals[i] - r_m for i in range(0, n, 8)]
    b_c = [b_vals[i] - b_m for i in range(0, n, 8)]
    denom = (
        math.sqrt(sum(x * x for x in r_c) / (len(r_c) + 1e-9))
        * math.sqrt(sum(x * x for x in b_c) / (len(b_c) + 1e-9))
        * len(r_c)
        + 1e-9
    )
    pearson = sum(r_c[i] * b_c[i] for i in range(len(r_c))) / denom
    f8 = _clamp((pearson + 1.0) / 2.0)

    # 9: aspect_ratio_ai — matches common AI output sizes (1:1, 3:2, 4:3, 16:9 etc.)
    ratio = orig_w / orig_h if orig_h > 0 else 1.0
    ai_ratios = [1.0, 0.667, 1.5, 1.333, 0.75, 0.563, 1.778, 1.25, 0.8]
    min_dist = min(abs(ratio - r) for r in ai_ratios)
    f9 = _clamp(1.0 - min_dist / 0.4)

    return [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9]


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_image_samples(
    task: str,
    seed: int = 42,
    max_per_class: int = 200,
) -> list[ImageSample]:
    """
    Load image samples for the given task.
    Tries to download from HuggingFace; falls back to hardcoded feature vectors.
    """
    cfg = IMAGE_TASK_CONFIGS[task]
    domain = cfg["domain"]

    if not _PIL_AVAILABLE:
        print("  [image_dataset] Pillow not installed — using fallback feature vectors.")
        return _fallback_image_samples(domain, seed=seed)

    try:
        from datasets import load_dataset  # type: ignore[import]
        return _load_hf_samples(domain, seed=seed, max_per_class=max_per_class)
    except Exception as exc:
        print(f"  [image_dataset] HuggingFace load failed ({exc}), using fallback.")
        return _fallback_image_samples(domain, seed=seed)


def _load_hf_samples(
    domain: str,
    seed: int,
    max_per_class: int,
) -> list[ImageSample]:
    from datasets import load_dataset  # type: ignore[import]

    rng = random.Random(seed)
    real_samples: list[ImageSample] = []
    ai_samples: list[ImageSample] = []

    # Real images — imagenette (10-class subset of ImageNet, no auth)
    try:
        real_ds = load_dataset("frgfm/imagenette", "160px", split="train", streaming=True)
        for i, row in enumerate(real_ds):
            if i >= max_per_class:
                break
            img = row.get("image") or row.get("img")
            if img is None:
                continue
            if not hasattr(img, "convert"):
                img = Image.fromarray(img)
            feats = _extract_image_features(img)
            real_samples.append(ImageSample(
                features=feats,
                label=LABEL_HUMAN,
                domain=domain,
                description=f"Real photo: {img.size[0]}×{img.size[1]} RGB",
            ))
    except Exception as e:
        print(f"    [image_dataset] Real image load failed: {e}")

    # AI-generated images — diffusiondb small subset
    try:
        ai_ds = load_dataset(
            "poloclub/diffusiondb", "2m_random_1k", split="train", streaming=True
        )
        for i, row in enumerate(ai_ds):
            if i >= max_per_class:
                break
            img = row.get("image") or row.get("img")
            if img is None:
                continue
            if not hasattr(img, "convert"):
                img = Image.fromarray(img)
            feats = _extract_image_features(img)
            prompt_snip = str(row.get("prompt", ""))[:50]
            ai_samples.append(ImageSample(
                features=feats,
                label=LABEL_AI_GENERATED,
                domain=domain,
                description=f"AI-generated ({img.size[0]}×{img.size[1]}): {prompt_snip}",
            ))
    except Exception as e:
        print(f"    [image_dataset] AI image load failed: {e}")

    if len(real_samples) < 10 or len(ai_samples) < 10:
        print("  [image_dataset] Insufficient HF data, switching to fallback.")
        return _fallback_image_samples(domain, seed=seed)

    # Synthesize AI-assisted by feature-level blending (40% real + 60% AI + noise)
    mixed_samples: list[ImageSample] = []
    for _ in range(min(len(real_samples), len(ai_samples), max_per_class)):
        r = rng.choice(real_samples)
        a = rng.choice(ai_samples)
        mixed_feats = [
            _clamp(r.features[i] * 0.4 + a.features[i] * 0.6 + rng.gauss(0, 0.04))
            for i in range(10)
        ]
        mixed_samples.append(ImageSample(
            features=mixed_feats,
            label=LABEL_AI_ASSISTED,
            domain=domain,
            description="Partially AI-edited: inpainting or style transfer applied",
        ))

    n = min(len(real_samples), len(ai_samples), len(mixed_samples), max_per_class)
    all_samples = real_samples[:n] + ai_samples[:n] + mixed_samples[:n]
    rng.shuffle(all_samples)

    print(
        f"  [image_dataset] Loaded {n} × 3 = {len(all_samples)} image samples "
        f"for domain '{domain}'"
    )
    return all_samples


# ---------------------------------------------------------------------------
# Hardcoded fallback feature vectors (no internet / no PIL required)
# ---------------------------------------------------------------------------

# Real photographs: low AI scores across the board
_FALLBACK_REAL_FEATURES = [
    [0.22, 0.38, 0.18, 0.42, 0.28, 0.12, 0.40, 0.22, 0.48, 0.45],
    [0.35, 0.45, 0.15, 0.38, 0.32, 0.08, 0.35, 0.18, 0.52, 0.40],
    [0.18, 0.30, 0.22, 0.50, 0.25, 0.15, 0.42, 0.28, 0.45, 0.55],
    [0.28, 0.42, 0.12, 0.35, 0.30, 0.10, 0.38, 0.20, 0.50, 0.35],
    [0.25, 0.35, 0.20, 0.45, 0.22, 0.18, 0.32, 0.25, 0.42, 0.60],
    [0.32, 0.48, 0.18, 0.40, 0.28, 0.12, 0.45, 0.15, 0.55, 0.42],
    [0.20, 0.32, 0.25, 0.55, 0.35, 0.08, 0.38, 0.32, 0.40, 0.38],
    [0.30, 0.40, 0.10, 0.32, 0.20, 0.20, 0.30, 0.22, 0.58, 0.50],
]

# AI-generated images: high AI scores
_FALLBACK_AI_FEATURES = [
    [0.85, 0.82, 0.88, 0.78, 0.82, 0.72, 0.88, 0.85, 0.82, 0.90],
    [0.80, 0.78, 0.85, 0.80, 0.85, 0.68, 0.85, 0.82, 0.78, 0.92],
    [0.82, 0.85, 0.90, 0.75, 0.80, 0.75, 0.90, 0.88, 0.80, 0.88],
    [0.88, 0.80, 0.82, 0.82, 0.78, 0.70, 0.82, 0.80, 0.85, 0.95],
    [0.78, 0.88, 0.88, 0.72, 0.85, 0.65, 0.88, 0.85, 0.82, 0.88],
    [0.85, 0.75, 0.85, 0.80, 0.82, 0.72, 0.85, 0.82, 0.78, 0.90],
    [0.82, 0.82, 0.80, 0.85, 0.80, 0.68, 0.92, 0.80, 0.85, 0.85],
    [0.80, 0.80, 0.92, 0.78, 0.88, 0.75, 0.80, 0.88, 0.80, 0.92],
]


def _fallback_image_samples(domain: str, seed: int = 42) -> list[ImageSample]:
    rng = random.Random(seed)
    samples: list[ImageSample] = []

    for real_f, ai_f in zip(_FALLBACK_REAL_FEATURES, _FALLBACK_AI_FEATURES):
        # Human
        samples.append(ImageSample(
            features=[_clamp(v + rng.gauss(0, 0.02)) for v in real_f],
            label=LABEL_HUMAN,
            domain=domain,
            description="Real photograph (fallback sample)",
        ))
        # AI-generated
        samples.append(ImageSample(
            features=[_clamp(v + rng.gauss(0, 0.02)) for v in ai_f],
            label=LABEL_AI_GENERATED,
            domain=domain,
            description="AI-generated image (fallback sample)",
        ))
        # AI-assisted: blend 40/60
        mixed = [
            _clamp(real_f[i] * 0.4 + ai_f[i] * 0.6 + rng.gauss(0, 0.04))
            for i in range(10)
        ]
        samples.append(ImageSample(
            features=mixed,
            label=LABEL_AI_ASSISTED,
            domain=domain,
            description="Partially AI-edited image (fallback sample)",
        ))

    rng.shuffle(samples)
    print(f"  [image_fallback] Loaded {len(samples)} hardcoded image samples for domain '{domain}'.")
    return samples


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------

class ImageSampleSampler:
    """Episode sampler — mirrors TextSampleSampler interface exactly."""

    def __init__(
        self,
        samples: list[ImageSample],
        episode_length: int = 50,
        seed: int | None = None,
    ) -> None:
        self._all = samples
        self._episode_length = episode_length
        self._rng = random.Random(seed)
        self._episode: list[ImageSample] = []
        self._idx = 0
        self._by_label: dict[int, list[ImageSample]] = {0: [], 1: [], 2: []}
        for s in samples:
            self._by_label[s.label].append(s)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = random.Random(seed)
        n_per = max(1, self._episode_length // 3)
        episode: list[ImageSample] = []
        for pool in self._by_label.values():
            if pool:
                episode.extend(self._rng.choices(pool, k=n_per))
        while len(episode) < self._episode_length:
            episode.append(self._rng.choice(self._all))
        self._rng.shuffle(episode)
        self._episode = episode[: self._episode_length]
        self._idx = 0

    def next(self) -> Optional[ImageSample]:
        if self._idx >= len(self._episode):
            return None
        s = self._episode[self._idx]
        self._idx += 1
        return s

    @property
    def done(self) -> bool:
        return self._idx >= len(self._episode)
