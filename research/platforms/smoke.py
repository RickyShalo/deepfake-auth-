"""Exercise public, fixed application controls in an empty disposable enrollment directory."""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import re
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops, ImageEnhance
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
EXPECTED = ("5c986f2f957d9d2cdfe77cebdabcbd5ccd780b9d0f0a62c7d674261077b7a40d",
            "93010eed7cdd517c4cbccc1593889fc7ae809006ad08297fd2452c356fd7be87")


def control(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Use the specified public control.")
    return Image.open(BytesIO(data)).convert("RGB")


def upload(image):
    out = BytesIO()
    image.save(out, format="PNG")
    out.seek(0)
    return out, "control.png"


def run(real, synthetic):
    from app import app
    from detector_runtime import community_device, screen_image
    client = app.test_client()
    scores = [screen_image(im, None).score for im in (real, synthetic)]
    results = {}
    def post(key, path, fields, expected):
        reply = client.post(path, data={"name": "control", **fields})
        assert reply.status_code == 200 and expected in reply.get_data(as_text=True), key
        results[key] = expected
        return reply.get_data(as_text=True)
    assert client.get("/").status_code == client.get("/liveness").status_code == 200
    photos = [real, ImageChops.offset(real, 1, 0), ImageEnhance.Brightness(real).enhance(1.02)]
    post("enrollment", "/enroll", {"photos": [upload(im) for im in photos]}, "Enrolled control using 3 photos")
    post("occupied_alias", "/enroll", {"photos": [upload(im) for im in photos]}, "already enrolled")
    accepted = post("same_source", "/verify", {"photo": upload(ImageEnhance.Brightness(real).enhance(.99))},
                    "Accepted: welcome back")
    post("synthetic", "/verify", {"photo": upload(synthetic)}, "Rejected: photo looks like a deepfake")
    for still in (True, False):
        start = client.post("/liveness/start", data={"name": "control", "neutral": upload(real)})
        assert start.status_code == 200 and start.json["gesture"] == "roll"
        rotated = real.rotate(18 if start.json["direction"] == "left" else -18, resample=Image.Resampling.BICUBIC)
        post("still" if still else "directed_rotation", "/liveness/verify",
             {"neutral": upload(real), "response": upload(real if still else rotated)},
             "Challenge failed" if still else "Challenge passed")
        post("used_challenge", "/liveness/verify", {}, "Challenge expired")
    return {"system": platform.system(), "machine": platform.machine(), "python": platform.python_version(),
            "torch": str(torch.__version__), "device": community_device(), "control_sha256": EXPECTED,
            "whole_image_logits": scores, "displayed_cosine": re.search(r"Cosine similarity: ([\d.]+)", accepted)[1],
            "controls": results}


if __name__ == "__main__":
    real, fake = (control(p, h) for p, h in zip(sys.argv[1:3], EXPECTED, strict=True))
    torch.set_num_threads(4)
    with TemporaryDirectory() as scratch:
        os.environ.update(DFA_TRIAL_STATION="0", DFA_DETECTOR="community", DFA_CHALLENGE_MODE="roll",
                          DFA_CROSS_FRAME_IDENTITY="0", DFA_ENROLL_DIR=scratch, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        result = run(real, fake)
    print(json.dumps(result, indent=2))
