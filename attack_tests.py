
"""
Level 1 (photo) and Level 2 (replay) attack tests.

Runs every attack through the same functions the web app uses
(verify_user for photo login, verify_live for live login) and saves:
    results/attack_results.csv
    results/attack_summary.md

Usage:
    python attack_tests.py --user <enrolled name>

Put test images in attacks/ (any that are missing are skipped):
    attacks/genuine/straight.jpg, left.jpg, right.jpg
        real webcam frames of the enrolled user (baseline + replay source)
    attacks/photo/*.jpg
        webcam pictures of a PRINTED photo or a PHONE SCREEN showing
        the user's photo (physical Level 1 attack)
    attacks/replay/straight.jpg, left.jpg, right.jpg
        webcam pictures of a phone PLAYING a recorded video of the user
        turning their head (physical Level 2 attack)
    attacks/impostor/*.jpg
        photos of someone who is not the user
    attacks/deepfake/*.jpg
        synthetic faces (falls back to datasets/selected/fake if present)

Also always runs a digital Level 1 simulation: each of the user's
sample photos (samples/*.png) is "recaptured" (perspective tilt, blur,
JPEG compression) and pushed through the live login.
"""

import argparse
import csv
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from face_utils import ENROLL_DIR, analyze, get_fake_score
from liveness import new_challenge, verify_live
from verify import verify_user


ATTACKS = Path("attacks")
OUTPUT = Path("results")
OUTPUT.mkdir(exist_ok=True)

IMAGE_TYPES = ("*.jpg", "*.jpeg", "*.png")
OPPOSITE = {"left": "right", "right": "left"}

rows = []


def images_in(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for pattern in IMAGE_TYPES for p in folder.glob(pattern))


def find(folder, stem):
    for path in images_in(folder):
        if path.stem.lower() == stem:
            return path
    return None


def record(attack, level, source, login, expected, success, messages, scores=None):
    outcome = "ACCEPTED" if success else "REJECTED"
    passed = (outcome == expected)
    scores = scores or {}

    rows.append({
        "attack": attack,
        "level": level,
        "source": source,
        "login": login,
        "expected": expected,
        "outcome": outcome,
        "test_passed": "yes" if passed else "NO",
        "reason": messages[0] if messages else "",
        "similarity": _fmt(scores.get("similarity")),
        "deepfake_score": _fmt(scores.get("fake")),
        "head_turn": _fmt(scores.get("turn")),
    })

    print(f"[{outcome:8}] {attack:28} {source:35} {messages[0] if messages else ''}")


def _fmt(value):
    return "" if value is None else f"{value:.4f}"


def photo_scores(image):
    # Same scores verify_user prints, for the CSV
    try:
        _, cropped, _ = analyze(image)
        return {"fake": get_fake_score(cropped)}
    except ValueError:
        return {}


def parse_similarity(messages):
    for message in messages:
        if message.startswith("Cosine similarity:"):
            return float(message.split(":")[1].split()[0])
    return None


def photo_login(attack, level, path, user, expected):
    image = Image.open(path)
    success, messages = verify_user(user, image)
    scores = photo_scores(image)
    scores["similarity"] = parse_similarity(messages)
    record(attack, level, str(path), "photo login", expected, success, messages, scores)


def live_login(attack, level, source, user, straight, turned_for, expected, token=None):
    # turned_for(direction) returns the frame to send for that challenge
    challenge = new_challenge(user)
    token = token or challenge["token"]
    success, messages, scores = verify_live(
        user, token, straight, turned_for(challenge["direction"])
    )
    if scores:
        scores["fake"] = max(scores["fake_straight"], scores["fake_turned"])
    record(attack, level, source, "live login", expected, success, messages, scores)
    return challenge["token"]


def recapture(image, tilt):
    # Simulates holding a printed/screen photo up to a webcam:
    # perspective tilt (photo turned around its vertical axis),
    # slight blur, lower contrast, JPEG compression
    image = image.convert("RGB")
    w, h = image.size
    shrink = abs(tilt) * h * 0.5

    if tilt > 0:   # right edge further away
        corners = [(0, 0), (w, shrink), (w, h - shrink), (0, h)]
    else:          # left edge further away
        corners = [(0, shrink), (w, 0), (w, h), (0, h - shrink)]

    image = image.transform(
        (w, h), Image.PERSPECTIVE,
        _perspective_coeffs(corners, [(0, 0), (w, 0), (w, h), (0, h)]),
        Image.BICUBIC, fillcolor=(235, 235, 235),
    )
    image = image.filter(ImageFilter.GaussianBlur(1.0))
    image = ImageEnhance.Contrast(image).enhance(0.85)

    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=60)
    return Image.open(io.BytesIO(buffer.getvalue()))


def _perspective_coeffs(dst, src):
    # Coefficients mapping output pixels (dst quad) back to input (src rect)
    matrix = []
    for (x, y), (u, v) in zip(dst, src):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    a = np.array(matrix, dtype=float)
    b = np.array(src, dtype=float).reshape(8)
    return np.linalg.solve(a, b).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True, help="enrolled user name")
    args = parser.parse_args()
    user = args.user.strip().lower()

    if not (ENROLL_DIR / f"{user}.pt").exists():
        raise SystemExit(f"{user} is not enrolled. Enroll first (web app or enroll.py).")

    # ---------- Baseline: genuine live user ----------
    genuine = {s: find(ATTACKS / "genuine", s) for s in ("straight", "left", "right")}
    have_genuine = all(genuine.values())

    if have_genuine:
        straight = Image.open(genuine["straight"])
        frames = {d: Image.open(genuine[d]) for d in ("left", "right")}

        used_token = live_login(
            "Genuine user (baseline)", "-", "attacks/genuine", user,
            straight, lambda d: frames[d], "ACCEPTED",
        )

        # ---------- Level 2: replay a captured login request ----------
        live_login(
            "Replay captured request", "2", "attacks/genuine + used token", user,
            straight, lambda d: frames[d], "REJECTED", token=used_token,
        )

        # ---------- Level 2: replay a recording of the wrong turn ----------
        live_login(
            "Replay recording (wrong turn)", "2", "attacks/genuine", user,
            straight, lambda d: frames[OPPOSITE[d]], "REJECTED",
        )
    else:
        print("Skipping genuine/replay-request tests: add attacks/genuine/straight, left, right")

    # ---------- Level 2: phone playing a recorded video ----------
    replay = {s: find(ATTACKS / "replay", s) for s in ("straight", "left", "right")}

    if all(replay.values()):
        straight = Image.open(replay["straight"])
        frames = {d: Image.open(replay[d]) for d in ("left", "right")}

        live_login(
            "Replay video (wrong turn)", "2", "attacks/replay", user,
            straight, lambda d: frames[OPPOSITE[d]], "REJECTED",
        )
        # Worst case: the recording happens to match the random direction
        live_login(
            "Replay video (lucky turn)", "2", "attacks/replay", user,
            straight, lambda d: frames[d], "REJECTED",
        )
        photo_login("Replay video frame", "2", replay["straight"], user, "REJECTED")
    else:
        print("Skipping physical replay tests: add attacks/replay/straight, left, right")

    # ---------- Level 1: physical photo attack ----------
    for path in images_in(ATTACKS / "photo"):
        photo_login("Photo attack (physical)", "1", path, user, "REJECTED")

        image = Image.open(path)
        live_login(
            "Photo attack (physical)", "1", str(path), user,
            image, lambda d, image=image: recapture(image, 0.25 if d == "left" else -0.25),
            "REJECTED",
        )

    # ---------- Level 1: digital simulation from sample photos ----------
    for path in images_in("samples"):
        image = Image.open(path)

        photo_login("Photo attack (digital sim)", "1", path, user, "REJECTED")

        # Attacker holds the photo up, then tilts it to fake the head turn
        live_login(
            "Photo attack, tilted (sim)", "1", str(path), user,
            recapture(image, 0.0),
            lambda d, image=image: recapture(image, 0.35 if d == "left" else -0.35),
            "REJECTED",
        )

    # ---------- Impostor ----------
    for path in images_in(ATTACKS / "impostor"):
        photo_login("Impostor", "-", path, user, "REJECTED")

    # ---------- Deepfake images ----------
    fakes = images_in(ATTACKS / "deepfake") or images_in("datasets/selected/fake")[:20]
    for path in fakes:
        photo_login("Deepfake image", "-", path, user, "REJECTED")

    save()


def save():
    if not rows:
        print("No tests ran.")
        return

    with open(OUTPUT / "attack_results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Summary table: one line per attack type and login path
    groups = {}
    for row in rows:
        key = (row["attack"], row["level"], row["login"], row["expected"])
        groups.setdefault(key, []).append(row)

    lines = [
        "# Attack test summary",
        "",
        "| Attack | Level | Login path | Expected | Accepted | Rejected | Tests passed |",
        "|---|---|---|---|---|---|---|",
    ]
    for (attack, level, login, expected), group in groups.items():
        accepted = sum(r["outcome"] == "ACCEPTED" for r in group)
        passed = sum(r["test_passed"] == "yes" for r in group)
        lines.append(
            f"| {attack} | {level} | {login} | {expected} | {accepted} | "
            f"{len(group) - accepted} | {passed}/{len(group)} |"
        )

    lines += ["", "Per-attempt scores: results/attack_results.csv"]
    summary = "\n".join(lines)
    (OUTPUT / "attack_summary.md").write_text(summary)

    print("\n" + summary)


if __name__ == "__main__":
    main()
