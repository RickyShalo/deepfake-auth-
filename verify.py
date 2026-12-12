"""Single transaction path for one-frame verification and live challenges."""
import math
import pickle
import sys
from zipfile import BadZipFile

import torch
from PIL import Image
from torch.nn.functional import cosine_similarity

from detector_runtime import screen_image
from face_utils import ENROLL_DIR, MATCH_THRESHOLD, clean_name, face_observation, get_embedding, usable_vector
from outcome import Outcome, score_text

PAIR_THRESHOLD = 0.50
ROLL_NEUTRAL = 10
ROLL_CHANGE = 12
YAW_NEUTRAL = 0.15
YAW_CHANGE = 0.25


def directed_change(start, end, direction, gesture):
    # The unmirrored yaw measurement and the eye-line angle use opposite signs.
    return (end - start) * (-1 if (direction == "left") == (gesture == "roll") else 1)


def tilt_matches(start, end, direction):
    return abs(start) <= ROLL_NEUTRAL and directed_change(start, end, direction, "roll") >= ROLL_CHANGE


def load_template(path):
    template = torch.load(path, map_location="cpu", weights_only=True)
    if not usable_vector(template):
        raise ValueError("Invalid enrollment template.")
    return template


def authenticate(name, first, *, response=None, direction=None, gesture="roll", pair_check=False):
    name = clean_name(name)
    live = response is not None
    if gesture not in {"roll", "yaw"} or (live and direction not in {"left", "right"}):
        raise ValueError("Unknown challenge configuration.")
    path = ENROLL_DIR / f"{name}.pt"
    images = (first, response) if live else (first,)
    frames, messages, embeddings = [], [], []
    template = None

    for index, image in enumerate(images):
        prefix = ("Starting frame — " if index == 0 else "Response frame — ") if live else ""
        row = {"size": list(image.size)}
        frames.append(row)

        def finish_frame(reason, *lines):
            row["reason"] = reason
            messages.extend(prefix + line for line in lines)
            return Outcome(reason, messages, frames)

        if index == 0:
            try:
                if not path.is_file():
                    return finish_frame("unknown_enrollment", f"{name} is not enrolled.")
            except OSError:
                return finish_frame("template_unavailable", "Could not look up this alias. Check the name or local storage.")
        try:
            face, crop, roll, yaw = face_observation(image, yaw=live and gesture == "yaw")
        except ValueError as error:
            return finish_frame("localization", f"Rejected: {error}")
        except (OSError, RuntimeError):
            return finish_frame("localization_unavailable", "Could not read the image or run face localization.")
        row["tilt_degrees"] = roll
        if yaw is not None:
            row["yaw"] = yaw
        try:
            screen = screen_image(image, crop)
        except (OSError, RuntimeError, ValueError):
            return finish_frame("model_unavailable", "Screen unavailable. Check the verified offline model files.")
        row.update(score=screen.score, threshold=screen.threshold)
        if screen.rejected:
            return finish_frame("synthetic_screen", "Rejected: photo looks like a deepfake.", screen.describe())

        if template is None:
            try:
                template = load_template(path)
            except (OSError, RuntimeError, ValueError, EOFError, IndexError, pickle.UnpicklingError, BadZipFile):
                return finish_frame("template_unavailable", screen.describe(), "Enrollment template could not be read.")
        try:
            embedding = get_embedding(face)
        except (OSError, RuntimeError, ValueError):
            return finish_frame("model_unavailable", screen.describe(), "Identity model unavailable. Check offline setup.")
        if not usable_vector(embedding):
            return finish_frame("identity", screen.describe(), "Rejected: could not measure identity similarity.")
        similarity = cosine_similarity(template, embedding, dim=0).item()
        if not math.isfinite(similarity):
            return finish_frame("identity", screen.describe(), "Rejected: could not measure identity similarity.")
        row["cosine"] = similarity
        scores = (screen.describe(), f"Cosine similarity: {score_text(similarity, MATCH_THRESHOLD)} (need {MATCH_THRESHOLD})")
        if similarity < MATCH_THRESHOLD:
            return finish_frame("identity", "Rejected: face does not match.", *scores)
        row["reason"] = "accepted"
        messages.extend(prefix + line for line in scores)
        if live and pair_check:
            embeddings.append(embedding)

    if not live:
        return Outcome("accepted", [f"Accepted: welcome back, {name}!"] + messages, frames)

    if gesture == "roll":
        start, end = (row["tilt_degrees"] for row in frames)
        moved = tilt_matches(start, end, direction)
        messages.append(f"Head tilt: {score_text(start, ROLL_NEUTRAL, 1, signed=True)}° to {end:+.1f}° "
                        f"(change {score_text(end-start, ROLL_CHANGE, 1, signed=True)}°).")
        instruction = "start upright and tilt in the prompted direction."
    else:
        start, end = (row["yaw"] for row in frames)
        change = directed_change(start, end, direction, gesture)
        moved = abs(start) <= YAW_NEUTRAL and change >= YAW_CHANGE
        messages.append(f"Head turn: {score_text(start, YAW_NEUTRAL, 3, signed=True)} to {end:+.3f} "
                        f"(directed change {score_text(change, YAW_CHANGE, 3, signed=True)}; need {YAW_CHANGE}).")
        instruction = "start facing forward and turn in the prompted direction."

    pair = None
    if pair_check:
        value = cosine_similarity(*embeddings, dim=0).item()
        if math.isfinite(value):
            pair = value
            messages.append(f"Cross-frame cosine similarity: {score_text(pair, PAIR_THRESHOLD)} (need {PAIR_THRESHOLD}).")
    if not moved:
        return Outcome("motion", ["Challenge failed: " + instruction] + messages, frames, pair)
    if pair_check and (pair is None or pair < PAIR_THRESHOLD):
        return Outcome("cross_frame_identity", ["Rejected: cross-frame identity check failed."] + messages, frames, pair)
    return Outcome("accepted", [f"Challenge passed: welcome back, {name}!"] + messages, frames, pair)


def verify_user(name, image, *, evidence=None):
    """Tuple interface used by the preserved benchmarks and command line."""
    result = authenticate(name, image)
    if evidence is not None:
        evidence.extend(result.frames)
    return result.passed, result.messages


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python verify.py <name> <photo>")
    with Image.open(sys.argv[2]) as photo:
        print("\n".join(authenticate(sys.argv[1], photo).messages))
