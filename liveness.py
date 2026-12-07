
import secrets
import threading
import time

import torch
import torch.nn.functional as F

from face_utils import (
    ENROLL_DIR,
    FAKE_THRESHOLD,
    MATCH_THRESHOLD,
    analyze,
    clean_name,
    get_embedding,
    get_fake_score,
)


# Liveness challenge (head turn):
# 1. the server picks a random direction and a one-time token
# 2. the browser takes frame 1 (looking straight) and frame 2 (after turning)
# 3. the server checks the head really turned the asked way, both frames are
#    the same person, neither frame looks like a deepfake, and the face
#    matches the enrolled template
#
# Level 1 (photo): a flat photo cannot turn its head, tilting it keeps the
#   nose in the same spot between the eyes, so the yaw check fails.
# Level 2 (replay): the direction is random and each token works once and
#   expires, so a recorded video or a captured request can't be reused.

CHALLENGE_SECONDS = 60     # token lifetime
STRAIGHT_LIMIT = 0.15      # |yaw| allowed for "looking straight"
TURN_THRESHOLD = 0.25      # yaw change needed for the turn
SAME_PERSON_THRESHOLD = 0.5  # cosine similarity between the two frames

DIRECTIONS = {"left": 1, "right": -1}  # the user's left / right

_challenges = {}
_lock = threading.Lock()


def new_challenge(name):
    name = clean_name(name)
    token = secrets.token_urlsafe(16)
    direction = secrets.choice(list(DIRECTIONS))

    with _lock:
        _challenges[token] = {
            "name": name,
            "direction": direction,
            "created": time.time(),
        }

    return {"token": token, "direction": direction, "seconds": CHALLENGE_SECONDS}


def _use_challenge(token, name):
    # Removes the token so it can never be used twice
    with _lock:
        challenge = _challenges.pop(token, None)

    if challenge is None:
        raise ValueError("challenge token is invalid or was already used")

    if time.time() - challenge["created"] > CHALLENGE_SECONDS:
        raise ValueError("challenge expired, please try again")

    if challenge["name"] != name:
        raise ValueError("challenge was issued for a different user")

    return challenge["direction"]


def verify_live(name, token, straight_image, turned_image):
    name = clean_name(name)
    path = ENROLL_DIR / f"{name}.pt"

    if not path.exists():
        return False, [f"{name} is not enrolled."], {}

    try:
        direction = _use_challenge(token, name)
    except ValueError as error:
        return False, [f"Rejected: {error}"], {}

    try:
        face1, crop1, yaw1 = analyze(straight_image)
        face2, crop2, yaw2 = analyze(turned_image)
    except ValueError as error:
        return False, [f"Rejected: {error}"], {}

    turn = (yaw2 - yaw1) * DIRECTIONS[direction]
    emb1, emb2 = get_embedding(face1), get_embedding(face2)
    same_person = F.cosine_similarity(emb1, emb2, dim=0).item()
    fake1, fake2 = get_fake_score(crop1), get_fake_score(crop2)

    template = torch.load(path)
    similarity = F.cosine_similarity(template, emb1, dim=0).item()

    scores = {
        "direction": direction,
        "yaw_straight": yaw1,
        "yaw_turned": yaw2,
        "turn": turn,
        "same_person": same_person,
        "fake_straight": fake1,
        "fake_turned": fake2,
        "similarity": similarity,
    }

    messages = [
        f"Challenge: turn {direction}",
        f"Head turn: {turn:.3f} (need {TURN_THRESHOLD})",
        f"Straight-frame yaw: {yaw1:.3f} (limit +/-{STRAIGHT_LIMIT})",
        f"Same person in both frames: {same_person:.4f} (need {SAME_PERSON_THRESHOLD})",
        f"Deepfake scores: {fake1:.4f} / {fake2:.4f} (limit {FAKE_THRESHOLD})",
        f"Cosine similarity: {similarity:.4f} (need {MATCH_THRESHOLD})",
    ]

    # Checks in order; the first one that fails decides the reason
    if abs(yaw1) > STRAIGHT_LIMIT:
        reason = "Rejected: first frame was not looking straight at the camera."
    elif turn < TURN_THRESHOLD:
        reason = f"Rejected: liveness failed, head did not turn {direction}."
    elif same_person < SAME_PERSON_THRESHOLD:
        reason = "Rejected: the two frames show different faces."
    elif max(fake1, fake2) >= FAKE_THRESHOLD:
        reason = "Rejected: photo looks like a deepfake."
    elif similarity < MATCH_THRESHOLD:
        reason = "Rejected: face does not match."
    else:
        return True, [f"Accepted: welcome back, {name}!"] + messages, scores

    return False, [reason] + messages, scores
