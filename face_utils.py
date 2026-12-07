
from pathlib import Path

import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from transformers import pipeline


# Enrolled face templates are saved here (one .pt file per user)
ENROLL_DIR = Path("enrollments")
ENROLL_DIR.mkdir(exist_ok=True)

# Thresholds (starting values, we still need to tune these)
MATCH_THRESHOLD = 0.6  # cosine similarity needed to accept a face
FAKE_THRESHOLD = 0.7   # deepfake score at or above this gets rejected (raised from 0.5: real webcam faces scored up to 0.54)
FACE_CONFIDENCE = 0.95 # MTCNN detections below this are ignored

# Load both pretrained models once so every request can reuse them
print("Loading FaceNet...", flush=True)
mtcnn = MTCNN(image_size=160, margin=12)
facenet = InceptionResnetV1(pretrained="vggface2").eval()

print("Loading Deepfake Detector...", flush=True)
detector = pipeline(
    "image-classification",
    model="prithivMLmods/Deep-Fake-Detector-v2-Model",
    device=-1,
)


def analyze(image):
    # Finds exactly one face and returns:
    #   face    - aligned 160x160 tensor for FaceNet
    #   cropped - face crop (PIL) for the deepfake detector
    #   yaw     - head-turn estimate from MTCNN landmarks (used by liveness)
    image = image.convert("RGB")

    boxes, probs, landmarks = mtcnn.detect(image, landmarks=True)

    if boxes is None:
        raise ValueError("expected exactly one face in the photo")

    # MTCNN returns object arrays; make them plain floats
    boxes = np.asarray(boxes, dtype=np.float32)
    probs = np.asarray(probs, dtype=np.float32)
    landmarks = np.asarray(landmarks, dtype=np.float32)

    # Ignore low-confidence detections (MTCNN sometimes finds
    # tiny "faces" in the background around 0.8 confidence)
    keep = probs >= FACE_CONFIDENCE
    boxes, landmarks = boxes[keep], landmarks[keep]

    if len(boxes) != 1:
        raise ValueError("expected exactly one face in the photo")

    # Crop the face from the box we kept
    face = mtcnn.extract(image, boxes, None)

    x1, y1, x2, y2 = boxes[0]
    cropped = image.crop((x1, y1, x2, y2))

    return face, cropped, head_yaw(landmarks[0])


def preprocess(image):
    # Kept for enroll.py / verify.py (same output as before)
    face, cropped, _ = analyze(image)
    return face, cropped


def head_yaw(points):
    # points = [left eye, right eye, nose, mouth left, mouth right] (image x, y)
    # How far the nose sits from the midpoint between the eyes, measured in
    # eye-distances. About 0 when looking straight at the camera.
    # Positive = nose toward the right side of the image
    #          = the person turned toward THEIR left (camera is not mirrored).
    # A flat photo keeps this ratio when it is tilted or moved, which is
    # why the head-turn challenge stops printed/screen photos.
    left_eye, right_eye, nose = points[0], points[1], points[2]
    eye_mid = (left_eye + right_eye) / 2
    eye_dist = np.linalg.norm(right_eye - left_eye)

    if eye_dist < 1:
        raise ValueError("face is too small")

    return float((nose[0] - eye_mid[0]) / eye_dist)


def get_embedding(face):
    with torch.no_grad():
        embedding = facenet(face.unsqueeze(0))

    return embedding[0]


def get_fake_score(cropped):
    results = detector(cropped, function_to_apply="softmax")

    return next(
        result["score"]
        for result in results
        if result["label"].lower() == "deepfake"
    )


def clean_name(name):
    name = name.strip().lower()

    if not name.isalnum():
        raise ValueError("name can only use letters and numbers")

    return name
