"""Offline synthetic-image screens used by the prototype and its research fallback."""
import hashlib
import json
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForImageClassification, CLIPImageProcessor
from outcome import score_text

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / "results/development/locked.json").read_text(encoding="utf-8"))
MODEL_DIR = ROOT / ".runtime/development/community"
INCUMBENT_REVISION = "3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093"
THRESHOLD = LOCK["config"]["calibration"]["threshold_01"]
if LOCK["candidate"] != "community-whole-pretrained" or THRESHOLD != 5.499437332153321:
    raise RuntimeError("Unexpected detector operating point.")


def selected_detector():
    name = os.environ.get("DFA_DETECTOR", "community")
    if name not in {"community", "incumbent"}:
        raise ValueError("DFA_DETECTOR must be community or incumbent.")
    return name


def verify_digest(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Missing offline model file {path.name}. See docs/MODELS.md.")
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError(f"Digest mismatch for {path.name}.")


@lru_cache(maxsize=1)
def incumbent_pipeline():
    from transformers import pipeline

    folder = Path(snapshot_download("prithivMLmods/Deep-Fake-Detector-v2-Model",
                                    revision=INCUMBENT_REVISION, local_files_only=True))
    expected = json.loads((ROOT / "results/validation/weights.json").read_text(encoding="utf-8"))
    for filename in ("config.json", "preprocessor_config.json", "model.safetensors"):
        verify_digest(folder / filename, expected[filename])
    return pipeline("image-classification", model=str(folder), device=-1,
                    model_kwargs={"use_safetensors": True, "local_files_only": True})


def community_device():
    requested = os.environ.get("DFA_DEVICE", "cpu")
    if requested == "cpu":
        return "cpu"
    if requested not in {"mps", "cuda", "auto"}:
        raise ValueError("DFA_DEVICE must be cpu, mps, cuda or auto.")
    for backend in ("cuda", "mps"):
        if requested in {"auto", backend}:
            runtime = torch.cuda if backend == "cuda" else torch.backends.mps
            if runtime.is_available():
                return backend
    if requested == "auto":
        return "cpu"
    raise ValueError(f"{requested} is unavailable in this PyTorch build or on this device. Use DFA_DEVICE=cpu.")


@lru_cache(maxsize=1)
def community_model():
    for filename in ("config.json", "preprocessor_config.json", "model.safetensors"):
        path = MODEL_DIR / filename
        verify_digest(path, LOCK["files"][path.relative_to(ROOT).as_posix()])
    spec = json.loads((MODEL_DIR / "preprocessor_config.json").read_text(encoding="utf-8"))
    processor = CLIPImageProcessor(**spec)
    model = AutoModelForImageClassification.from_pretrained(
        MODEL_DIR, local_files_only=True, trust_remote_code=False, use_safetensors=True)
    device = community_device()
    return processor, model.eval().to(device), device


@dataclass(frozen=True)
class Screen:
    detector: str
    score: float
    threshold: float

    @property
    def rejected(self):
        return self.score >= self.threshold

    def describe(self):
        if self.detector == "community":
            return f"Community Forensics raw logit: {score_text(self.score, self.threshold, 6)} (reject at ≥ {self.threshold})"
        return f"Deepfake score: {score_text(self.score, self.threshold)} (limit {self.threshold})"


def screen_image(image, cropped, detector=None):
    name = detector or selected_detector()
    if name == "incumbent":
        outputs = incumbent_pipeline()(cropped, function_to_apply="softmax")
        score = next(item["score"] for item in outputs if item["label"].lower() == "deepfake")
        result = Screen(name, score, 0.5)
    elif name == "community":
        processor, model, device = community_model()
        with torch.inference_mode():
            # The pinned CLIP processor converts non-RGB inputs and reuses RGB unchanged.
            pixels = processor(images=image, return_tensors="pt").pixel_values
            result = Screen(name, model(pixel_values=pixels.to(device)).logits.item(), THRESHOLD)
    else:
        raise ValueError("Unknown detector.")
    if not math.isfinite(result.score):
        raise ValueError("Non-finite detector score.")
    return result
