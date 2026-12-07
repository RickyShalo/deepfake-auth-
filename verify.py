
import sys

import torch
import torch.nn.functional as F
from PIL import Image

from face_utils import (
    ENROLL_DIR,
    MATCH_THRESHOLD,
    analyze_face,
    clean_name,
    get_embedding,
)


from detector_runtime import screen_image


def check_frame(name, image, *, evidence=None):
    # Login is accepted only if the photo is NOT flagged as a deepfake
    # AND the face matches the enrolled template
    name = clean_name(name)
    path = ENROLL_DIR / f"{name}.pt"

    row = {"size": list(image.size)}
    if evidence is not None:
        evidence.append(row)

    if not path.exists():
        row["reason"] = "unknown_enrollment"
        return False, [f"{name} is not enrolled."], None

    try:
        face, cropped, tilt = analyze_face(image)
    except ValueError as error:
        row["reason"] = "localization"
        return False, [f"Rejected: {error}"], None

    # Step 1: deepfake check
    screen = screen_image(image, cropped)
    row.update(score=screen.score, threshold=screen.threshold, tilt_degrees=tilt)
    if screen.rejected:
        row["reason"] = "synthetic_screen"
        return False, ["Rejected: photo looks like a deepfake.", screen.describe()], tilt

    template = torch.load(path, map_location="cpu", weights_only=True)
    similarity = F.cosine_similarity(
        template, get_embedding(face), dim=0
    ).item()

    row.update(cosine=similarity, reason="accepted" if similarity >= MATCH_THRESHOLD else "identity")
    messages = [
        screen.describe(),
        f"Cosine similarity: {similarity:.4f} (need {MATCH_THRESHOLD})",
    ]

    if similarity >= MATCH_THRESHOLD:
        return True, messages, tilt

    return False, ["Rejected: face does not match."] + messages, tilt


def verify_user(name, image, *, evidence=None):
    success, messages, _ = check_frame(name, image, evidence=evidence)
    if success:
        messages = [f"Accepted: welcome back, {clean_name(name)}!"] + messages
    return success, messages


def tilt_matches(start, end, direction):
    change = end - start
    directed_change = -change if direction == "left" else change
    return abs(start) <= 10 and directed_change >= 12


def verify_challenge(name, neutral, response, direction, *, evidence=None):
    measurements = []
    angles = []
    for label, image in (("Starting frame", neutral), ("Response frame", response)):
        passed, messages, angle = check_frame(name, image, evidence=evidence)
        measurements.extend(f"{label} — {message}" for message in messages)
        if not passed:
            return False, measurements
        angles.append(angle)

    start, end = angles
    change = end - start
    measurements.append(f"Head tilt: {start:.1f}° to {end:.1f}° (change {change:+.1f}°).")
    if not tilt_matches(start, end, direction):
        return False, ["Challenge failed: start upright and tilt in the prompted direction."] + measurements
    return True, [f"Challenge passed: welcome back, {clean_name(name)}!"] + measurements


if __name__ == "__main__":
    # Usage: python verify.py <name> photo.jpg
    if len(sys.argv) != 3:
        print("Usage: python verify.py <name> <photo>")
        sys.exit(1)

    success, messages = verify_user(sys.argv[1], Image.open(sys.argv[2]))

    print("\n".join(messages))
