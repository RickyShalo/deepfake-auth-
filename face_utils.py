
from math import atan2, degrees, hypot, isfinite
from pathlib import Path, PureWindowsPath
import os
import json
from importlib.util import find_spec

import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from detector_runtime import ROOT, incumbent_pipeline, screen_image, verify_digest


# Enrolled face templates are saved here (one .pt file per user)
ENROLL_DIR = Path(os.environ.get("DFA_ENROLL_DIR", "enrollments"))
ENROLL_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)

# Thresholds (starting values, we still need to tune these)
MATCH_THRESHOLD = 0.6  # cosine similarity needed to accept a face
FAKE_THRESHOLD = 0.5   # deepfake score at or above this gets rejected
FACE_CONFIDENCE = 0.95 # MTCNN detections below this are ignored

# Load both pretrained models once so every request can reuse them
print("Loading FaceNet...", flush=True)
expected_weights = json.loads((ROOT / "results/validation/weights.json").read_text(encoding="utf-8"))
for filename in ("pnet.pt", "rnet.pt", "onet.pt"):
    verify_digest(Path(find_spec("facenet_pytorch").origin).parent / "data" / filename, expected_weights[filename])
checkpoint = Path(torch.hub.get_dir()).parent / "checkpoints" / "20180402-114759-vggface2.pt"
verify_digest(checkpoint, expected_weights[checkpoint.name])
mtcnn = MTCNN(image_size=160, margin=12)
facenet = InceptionResnetV1(pretrained="vggface2").eval()

def __getattr__(name):
    # The historical evaluation inspects the pipeline directly.
    if name == "detector":
        return incumbent_pipeline()
    raise AttributeError(name)


def face_observation(image, *, yaw=False):
    # Same steps as test_models.py:
    # face tensor for FaceNet, cropped face for the detector
    image = image.convert("RGB")

    boxes, probs, landmarks = mtcnn.detect(image, landmarks=True)

    # Ignore low-confidence detections (MTCNN sometimes finds
    # tiny "faces" in the background around 0.8 confidence)
    if boxes is not None:
        keep = probs >= FACE_CONFIDENCE
        boxes = boxes[keep]
        landmarks = landmarks[keep]

    if boxes is None or len(boxes) != 1:
        raise ValueError("expected exactly one face in the photo")

    # Crop the face from the box we kept
    face = mtcnn.extract(image, boxes, None)

    x1, y1, x2, y2 = boxes[0]
    cropped = image.crop((x1, y1, x2, y2))

    left_eye, right_eye = landmarks[0][:2]
    dx, dy = right_eye - left_eye
    angle = degrees(atan2(dy, dx))
    if not isfinite(angle):
        raise ValueError("could not measure eye landmarks")
    return face, cropped, angle, head_yaw(landmarks[0]) if yaw else None


def head_yaw(points):
    # Positive displacement in the raw image corresponds to the subject's left.
    # Measured along the eye line, so rotating a flat photo in its own plane adds no "turn".
    left, right, nose = points[:3]
    ex, ey = float(right[0] - left[0]), float(right[1] - left[1])
    distance = hypot(ex, ey)
    if not isfinite(distance) or distance < 1:
        raise ValueError("eye spacing is too small to measure a head turn")
    nx = float(nose[0]) - (float(left[0]) + float(right[0])) / 2
    ny = float(nose[1]) - (float(left[1]) + float(right[1])) / 2
    value = (nx * ex + ny * ey) / distance ** 2
    if not isfinite(value):
        raise ValueError("could not measure a head turn")
    return value


def analyze_face(image):
    # Historical evaluators consume the original three-value interface.
    face, cropped, roll, _ = face_observation(image)
    return face, cropped, roll


def preprocess(image):
    face, cropped, _ = analyze_face(image)
    return face, cropped


def get_embedding(face):
    with torch.no_grad():
        embedding = facenet(face.unsqueeze(0))

    return embedding[0]


def get_fake_score(cropped):
    return screen_image(cropped, cropped, detector="incumbent").score


def clean_name(name):
    name = name.strip().lower()

    if not name.isalnum():
        raise ValueError("name can only use letters and numbers")

    if os.name == "nt" and PureWindowsPath(f"{name}.pt").is_reserved():
        raise ValueError("choose a name that is available as a Windows filename")

    return name
