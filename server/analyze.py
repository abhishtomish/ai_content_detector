"""
Analysis API for the AI Content Detector web UI.

Endpoints:
    POST /api/analyze/text   — body: { text: str }
    POST /api/analyze/image  — multipart: file (image/*)
    POST /api/analyze/video  — multipart: file (video/*)

All return:
    {
      "decision":      "human" | "ai_assisted" | "ai_generated",
      "confidence":    0.0-1.0,
      "scores":        { "human": float, "ai_assisted": float, "ai_generated": float },
      "ai_score":      0.0-1.0,  (raw weighted feature score)
      "features":      list[float],
      "feature_names": list[str],
      "feature_hints": list[str],
      "error":         null | str
    }
"""

from __future__ import annotations

import io
import math
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from dataset import _extract_features as _text_features
from image_dataset import _extract_image_features, _clamp
from video_dataset import _extract_video_features, _MAX_FRAMES

router = APIRouter(prefix="/api/analyze", tags=["analyze"])

# ---------------------------------------------------------------------------
# Feature metadata
# ---------------------------------------------------------------------------

_TEXT_FEATURE_META = [
    ("Avg word length",         "high = longer formal words = AI"),
    ("Pronoun deficit",         "high = avoids I/me/my = AI"),
    ("Avg sentence length",     "high = longer sentences = AI"),
    ("Sentence uniformity",     "high = consistent length = AI"),
    ("Hedge phrase density",    "high = Furthermore/In conclusion = AI"),
    ("List structure",          "high = bullet points = AI"),
    ("Contraction deficit",     "high = avoids don't/I'm = AI"),
    ("Formal transition density","high = Therefore/With respect to = AI"),
    ("Special punctuation",     "high = colons/semicolons = AI"),
    ("Text length",             "high = longer answer = AI"),
]

_IMAGE_FEATURE_META = [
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

_VIDEO_FEATURE_META = [
    ("Temporal smoothness",     "high = too-smooth motion = AI"),
    ("Background stability",    "high = static background = AI"),
    ("Sharpness uniformity",    "high = always sharp = AI"),
    ("Color consistency",       "high = stable colors = AI"),
    ("Flicker absence",         "high = no brightness noise = AI"),
    ("Compression absence",     "high = no MPEG blocking = AI"),
    ("Temporal color drift",    "high = no color shift = AI"),
    ("Resolution consistency",  "high = focus unchanging = AI"),
    ("Face fraction",           "high = face-heavy content (deepfake)"),
    ("Clip brevity",            "high = short clip = AI"),
]

_TEXT_WEIGHTS  = [0.08, 0.15, 0.07, 0.10, 0.18, 0.10, 0.12, 0.12, 0.05, 0.03]
_IMAGE_WEIGHTS = [0.10, 0.10, 0.12, 0.10, 0.10, 0.08, 0.15, 0.12, 0.10, 0.03]
_VIDEO_WEIGHTS = [0.18, 0.12, 0.10, 0.12, 0.10, 0.08, 0.12, 0.08, 0.05, 0.05]


# ---------------------------------------------------------------------------
# Feature → probability conversion
# ---------------------------------------------------------------------------

def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _features_to_result(
    features: list[float],
    weights: list[float],
    feature_meta: list[tuple[str, str]],
    modality: str,
) -> dict:
    ai_score = _clamp(sum(w * f for w, f in zip(weights, features)))
    scale = 12.0
    logits = [
        -((ai_score - 0.15) ** 2) * scale,
        -((ai_score - 0.50) ** 2) * scale,
        -((ai_score - 0.85) ** 2) * scale,
    ]
    probs = _softmax(logits)
    decision_idx = probs.index(max(probs))
    labels = ["human", "ai_assisted", "ai_generated"]

    return {
        "modality": modality,
        "decision": labels[decision_idx],
        "confidence": round(max(probs), 3),
        "scores": {
            "human":        round(probs[0], 3),
            "ai_assisted":  round(probs[1], 3),
            "ai_generated": round(probs[2], 3),
        },
        "ai_score": round(ai_score, 3),
        "features": [round(f, 3) for f in features],
        "feature_names": [m[0] for m in feature_meta],
        "feature_hints": [m[1] for m in feature_meta],
        "error": None,
    }


def _error_result(modality: str, msg: str) -> dict:
    return {
        "modality": modality,
        "decision": None,
        "confidence": 0.0,
        "scores": {"human": 0.0, "ai_assisted": 0.0, "ai_generated": 0.0},
        "ai_score": 0.0,
        "features": [],
        "feature_names": [],
        "feature_hints": [],
        "error": msg,
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/text")
async def analyze_text(text: str = Form(...)) -> JSONResponse:
    """Analyze raw text for AI authorship signals."""
    text = text.strip()
    if not text:
        return JSONResponse(_error_result("text", "Empty text submitted."))
    features = _text_features(text)
    result = _features_to_result(features, _TEXT_WEIGHTS, _TEXT_FEATURE_META, "text")
    return JSONResponse(result)


@router.post("/image")
async def analyze_image(file: UploadFile = File(...)) -> JSONResponse:
    """Analyze an uploaded image for AI generation signals."""
    try:
        from PIL import Image
    except ImportError:
        return JSONResponse(_error_result("image", "Pillow not installed on server."))

    ct = file.content_type or ""
    if ct and not ct.startswith("image/"):
        return JSONResponse(_error_result("image", f"Expected an image file, got {ct}."))

    try:
        data = await file.read()
        img = Image.open(io.BytesIO(data))
        features = _extract_image_features(img)
    except Exception as exc:
        return JSONResponse(_error_result("image", f"Image processing failed: {exc}"))

    result = _features_to_result(features, _IMAGE_WEIGHTS, _IMAGE_FEATURE_META, "image")
    result["filename"] = file.filename
    return JSONResponse(result)


@router.post("/video")
async def analyze_video(file: UploadFile = File(...)) -> JSONResponse:
    """Analyze an uploaded video for AI generation signals via temporal features."""
    try:
        import imageio
        from PIL import Image
    except ImportError:
        return JSONResponse(
            _error_result("video", "imageio / Pillow not installed on server.")
        )

    ct = file.content_type or ""
    if ct and not ct.startswith("video/"):
        return JSONResponse(_error_result("video", f"Expected a video file, got {ct}."))

    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    tmp_path = None
    try:
        data = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        reader = imageio.get_reader(tmp_path)
        frames: list = []
        for i, frame in enumerate(reader):
            if i >= _MAX_FRAMES:
                break
            frames.append(Image.fromarray(frame))
        reader.close()

        if not frames:
            return JSONResponse(_error_result("video", "Could not extract frames from video."))

        features = _extract_video_features(frames)
    except Exception as exc:
        return JSONResponse(_error_result("video", f"Video processing failed: {exc}"))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    result = _features_to_result(features, _VIDEO_WEIGHTS, _VIDEO_FEATURE_META, "video")
    result["filename"] = file.filename
    result["frames_analyzed"] = len(frames)
    return JSONResponse(result)
