"""Paired identity measurements on one shared MTCNN crop. CPU inference only."""
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from facenet_pytorch import InceptionResnetV1, MTCNN, extract_face, fixed_image_standardization
from facenet_pytorch.models.inception_resnet_v1 import get_torch_home

from research.sensory.contrast import contrast_view


@lru_cache(maxsize=1)
def models():
    """Use the shipped weight lock without initializing a station or enrollment store."""
    from detector_runtime import ROOT, verify_digest

    expected = json.loads((ROOT / "results/validation/weights.json").read_text())
    data = Path(find_spec("facenet_pytorch").origin).parent / "data"
    for name in ("pnet.pt", "rnet.pt", "onet.pt"):
        verify_digest(data / name, expected[name])
    checkpoint = Path(get_torch_home()) / "checkpoints/20180402-114759-vggface2.pt"
    verify_digest(checkpoint, expected[checkpoint.name])
    detector = MTCNN(image_size=160, margin=12).eval().requires_grad_(False)
    identity = InceptionResnetV1(pretrained="vggface2").eval().requires_grad_(False)
    return detector, identity


@dataclass(frozen=True)
class Observation:
    reason: str
    localize_ms: float
    a: torch.Tensor | None = None
    b: torch.Tensor | None = None
    a_ms: float | None = None
    b_ms: float | None = None


def _localize(image, detector):
    rgb = image.convert("RGB")
    if min(rgb.size) < detector.min_face_size:
        return None, "too_small"
    boxes, probs, points = detector.detect(rgb, landmarks=True)
    if boxes is None:
        return None, "no_face"
    selected = np.flatnonzero(probs >= 0.95)
    if len(selected) != 1:
        return None, "low_confidence" if len(selected) == 0 else "multiple_faces"
    index = selected[0]
    dx, dy = points[index][1] - points[index][0]
    if not math.isfinite(math.atan2(dy, dx)):
        return None, "invalid_eye_landmarks"
    # MTCNN.extract calls this exact margin/crop/PIL-bilinear helper, then standardizes.
    crop = extract_face(rgb, boxes[index], detector.image_size, detector.margin)
    return crop, "ok"


def _adapt(crop):
    rgb = Image.fromarray(crop.to(torch.uint8).permute(1, 2, 0).numpy())
    rendered = np.asarray(contrast_view(rgb), dtype=np.float32)
    return torch.from_numpy(rendered).permute(2, 0, 1).contiguous()


@torch.inference_mode()
def encode(image: Image.Image, *, reverse=False) -> Observation:
    detector, identity = models()
    start = perf_counter()
    crop, reason = _localize(image, detector)
    localize_ms = (perf_counter() - start) * 1000
    if crop is None:
        return Observation(reason, localize_ms)

    embeddings, times = {}, {}
    for arm in ("b", "a") if reverse else ("a", "b"):
        start = perf_counter()
        pixels = _adapt(crop) if arm == "b" else crop
        face = fixed_image_standardization(pixels)
        embeddings[arm] = identity(face.unsqueeze(0))[0]
        times[arm] = (perf_counter() - start) * 1000
        if not torch.isfinite(embeddings[arm]).all():
            raise ValueError("Nonfinite FaceNet embedding")
    return Observation(reason, localize_ms, embeddings["a"], embeddings["b"], times["a"], times["b"])


def template(embeddings):
    """Apply the shipped enrollment arithmetic to eligible images of one participant."""
    if len(embeddings) < 3:
        raise ValueError("At least three enrollment embeddings are required")
    mean = torch.stack(embeddings).mean(dim=0)
    if not torch.isfinite(mean).all() or mean.norm().item() == 0:
        raise ValueError("No finite template direction")
    return F.normalize(mean, dim=0)


def cosine(enrolled, probe):
    return F.cosine_similarity(enrolled, probe, dim=0).item()
