"""Opt-in local trial measurements. The schema omits names, files and frames."""
import json
import os
from pathlib import Path
from secrets import token_hex
from threading import Lock

KINDS = {"genuine", "print", "phone_photo", "video_replay"}
LOCK = Lock()
DEFAULT_LOG = Path(__file__).resolve().parent / "results/private-trials/trials.jsonl"


def record(kind, route, detector, outcome, *, direction=None, source_unit=None, acquisition=None,
           gesture=None, pair_check=False):
    if kind not in KINDS:
        return None
    trial_id = token_hex(6)
    # Preserve the historical opt-in scope. Poses observed before a screen
    # outage can appear on the result page but do not enter the private log.
    frames = [frame if "score" in frame else
              {k: v for k, v in frame.items() if k not in ("tilt_degrees", "yaw")}
              for frame in outcome.frames]
    row = dict(id=trial_id, kind=kind, route=route, detector=detector,
               passed=outcome.passed, reason=outcome.reason, frames=frames, direction=direction)
    row.update(source_unit=source_unit, acquisition=acquisition,
               liveness=("not_applicable" if route != "challenge" else
                         "passed" if outcome.passed or outcome.reason == "cross_frame_identity" else
                         "failed" if outcome.reason == "motion" else "not_evaluated"))
    if route == "challenge":
        row.update(challenge_mode=gesture, cross_frame_required=pair_check, pair_cosine=outcome.pair_cosine)
    path = trial_log_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with LOCK, os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
    return trial_id

# A unit identifies one original source or capture session across repeated presentations.
STEPS = (
    ("genuine", "photo", "upload", 1, 1, "Fresh genuine photo login"),
    ("genuine", "challenge", "camera", 2, 2, "Genuine live challenge"),
    ("print", "photo", "camera", 3, 1, "Printed photograph · single frame"),
    ("print", "challenge", "camera", 3, 1, "Printed photograph · challenge"),
    ("phone_photo", "photo", "camera", 3, 1, "Phone-displayed photograph · single frame"),
    ("phone_photo", "challenge", "camera", 3, 1, "Phone-displayed photograph · challenge"),
    ("video_replay", "photo", "camera", 4, 1, "Prerecorded video · single frame"),
    ("video_replay", "challenge", "camera", 4, 1, "Prerecorded video · challenge"),
)


def trial_log_path():
    return Path(os.environ.get("DFA_TRIAL_LOG", DEFAULT_LOG))


def read_notes(path):
    notes = json.loads(path.read_text()) if path.exists() else {}
    if not isinstance(notes, dict):
        raise ValueError("Private trial notes must be a JSON object.")
    return notes


def load_trials(path=None):
    path = trial_log_path() if path is None else path
    with LOCK:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    # Validate the shared row structure before counting anything. Earlier logs
    # lack the optional gesture and pair fields, which keep their defaults.
    for row in rows:
        if (not isinstance(row, dict)
                or not all(isinstance(row.get(k), str) and row[k]
                           for k in ("id", "kind", "route", "detector", "reason"))
                or row["kind"] not in KINDS
                or not isinstance(row.get("passed"), bool)
                or not isinstance(row.get("frames"), list)
                or not all(isinstance(frame, dict) for frame in row["frames"])):
            raise ValueError("Malformed private trial record.")
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError("Duplicate trial IDs in private log.")
    annotations = read_notes(path.with_name("annotations.json"))
    if annotations.keys() - ids:
        raise ValueError("A private provenance note refers to a missing trial.")
    for note in annotations.values():
        if (not isinstance(note, dict) or not isinstance(note.get("observed_kind"), str)
                or not isinstance(note.get("note"), str)):
            raise ValueError("Malformed private provenance note.")
    for row in rows:
        note = annotations.get(row["id"])
        medium = note["observed_kind"] if note is not None else row["kind"]
        if medium not in KINDS | {"unknown"}:
            raise ValueError("Unrecognized recorded medium in private trial evidence.")
        row.update(observed_kind=medium, medium_note=note["note"] if note is not None else None)
    return rows


def matches_condition(row, kind, route, acquisition):
    return (row["detector"] == "community" and row["kind"] == row["observed_kind"] == kind
            and row["route"] == route and row.get("acquisition") == acquisition
            and (route != "challenge" or (row.get("challenge_mode", "roll") == "roll"
                                          and not row.get("cross_frame_required", False))))


def completed_attempt(row):
    return row.get("reason") in {"accepted", "identity", "synthetic_screen", "motion", "localization"}
