import os
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from secrets import choice, token_hex
from threading import Lock
from time import monotonic

from flask import Flask, abort, jsonify, render_template, request, session
from PIL import Image, UnidentifiedImageError

from detector_runtime import selected_detector
from enroll import MIN_PHOTOS, enroll_user
from face_utils import clean_name
from outcome import Outcome
from trial_log import KINDS, STEPS, completed_attempt, load_trials, matches_condition, read_notes, record, trial_log_path
from verify import authenticate


@dataclass(frozen=True)
class Challenge:
    name: str
    direction: str
    expires: float
    digest: bytes
    kind: str | None
    unit: int | None
    gesture: str
    pair_check: bool


def challenge_config(gesture, pair):
    if gesture not in {"roll", "yaw"} or pair not in {"0", "1"}:
        raise ValueError("Use DFA_CHALLENGE_MODE=roll or yaw and DFA_CROSS_FRAME_IDENTITY=0 or 1.")
    return gesture, pair == "1"


app = Flask(__name__, static_folder="statics", static_url_path="/static")
app.secret_key = token_hex(32)
app.config["TRIAL_STATION"] = os.environ.get("DFA_TRIAL_STATION") == "1"
app.config["CHALLENGE_MODE"], app.config["PAIR_CHECK"] = challenge_config(
    os.environ.get("DFA_CHALLENGE_MODE", "roll"), os.environ.get("DFA_CROSS_FRAME_IDENTITY", "0"))
app.config["MAX_CONTENT_LENGTH"] = 52 * 1024 * 1024
challenges = {}
challenge_lock = Lock()


@app.context_processor
def interface_labels():
    return dict(trial_station=app.config["TRIAL_STATION"], gesture=app.config["CHALLENGE_MODE"],
                pair_check=app.config["PAIR_CHECK"], detector_label="Experimental Community Forensics"
                if selected_detector() == "community" else "Incumbent ViT (research fallback)")


def result(title, route, kind, outcome, **context):
    trial_id = record(kind, route, selected_detector(), outcome, **context)
    return render_template("result.html", title=title, route=route, outcome=outcome, trial_id=trial_id)


def recording_choice():
    kind = request.form.get("trial")
    if not app.config["TRIAL_STATION"]:
        return kind, None
    unit = request.form.get("source_unit", "")
    if (kind not in KINDS or request.form.get("opt_in") != "yes"
            or not 1 <= len(unit) <= 2 or not unit.isascii() or not unit.isdecimal() or not 1 <= int(unit) <= 99):
        abort(400, description="Choose a trial type and source number, then explicitly opt in to local recording.")
    return kind, int(unit)


def open_frame(upload):
    image = Image.open(upload.stream)
    if image.width * image.height > 24_000_000:
        image.close()
        raise ValueError("Choose an image of 24 megapixels or less.")
    return image


@app.get("/trials")
def trial_station():
    if not app.config["TRIAL_STATION"]:
        abort(404)
    records = load_trials()
    unavailable = read_notes(trial_log_path().with_name("availability.json"))
    steps = []
    for kind, route, acquisition, unit, target, title in STEPS:
        rows = [r for r in records if completed_attempt(r) and matches_condition(r, kind, route, acquisition)]
        steps.append(dict(title=title, kind=kind, route=route, acquisition=acquisition, unit=unit,
                          target=target, completed=len(rows), unavailable=unavailable.get(kind)))
    return render_template("trials.html", steps=steps)


@app.get("/")
def index():
    return render_template("index.html", min_photos=MIN_PHOTOS)


@app.post("/enroll")
def enroll():
    files = [f for f in request.files.getlist("photos") if f.filename]
    frames = []
    try:
        if len(files) > 32:
            raise ValueError("Choose at most 32 photos for one enrollment.")
        with ExitStack() as stack:
            images = [stack.enter_context(open_frame(f)) for f in files]
            passed, messages = enroll_user(request.form.get("name", ""), images, evidence=frames)
        reason = "enrolled" if passed else ("insufficient_accepted" if frames else "enrollment_rejected")
        outcome = Outcome(reason, messages, frames)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
        outcome = Outcome("invalid_input", ["Could not read the enrollment images. Choose supported images within the size limit."], frames)
    except ValueError as error:
        outcome = Outcome("invalid_input", [str(error)], frames)
    return result("Enrollment", "enroll", request.form.get("trial"), outcome)


@app.post("/verify")
def verify():
    kind, unit = recording_choice()
    acquisition = "camera" if request.form.get("capture_mode") == "camera" else "upload"
    file = request.files.get("photo")
    try:
        if file is None or not file.filename:
            raise ValueError("Please choose a photo.")
        with open_frame(file) as image:
            outcome = authenticate(request.form.get("name", ""), image)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
        outcome = Outcome("invalid_input", ["Could not read this image. Choose a supported photo within the size limit."])
    except ValueError as error:
        outcome = Outcome("invalid_input", [str(error)])
    return result("Photo login · testing only", "photo", kind, outcome, source_unit=unit, acquisition=acquisition)


@app.get("/liveness")
def liveness():
    return render_template("liveness.html")


@app.post("/liveness/start")
def start_challenge():
    try:
        name = clean_name(request.form.get("name", ""))
    except ValueError as error:
        return jsonify(error=str(error)), 400
    neutral = request.files.get("neutral")
    if neutral is None:
        return jsonify(error="Capture your starting position first."), 400
    data = neutral.read()
    if not data:
        return jsonify(error="The starting frame is empty. Retry capture."), 400
    kind, unit = recording_choice()
    direction = choice(("left", "right"))
    challenge_id = token_hex(16)
    now = monotonic()
    challenge = Challenge(name, direction, now + 45, sha256(data).digest(), kind if kind in KINDS else None,
                          unit, app.config["CHALLENGE_MODE"], app.config["PAIR_CHECK"])
    with challenge_lock:
        for key in [key for key, item in challenges.items() if item.expires < now]:
            del challenges[key]
        challenges.pop(session.get("challenge"), None)
        challenges[challenge_id] = challenge
    session["challenge"] = challenge_id
    return jsonify(direction=direction, gesture=challenge.gesture, id=challenge_id)


@app.post("/liveness/cancel")
def cancel_challenge():
    challenge_id = request.form.get("id")
    if challenge_id and challenge_id == session.get("challenge"):
        with challenge_lock:
            challenges.pop(challenge_id, None)
    return "", 204


@app.post("/liveness/verify")
def finish_challenge():
    with challenge_lock:
        challenge = challenges.pop(session.pop("challenge", None), None)
    try:
        if not challenge or monotonic() > challenge.expires:
            raise ValueError("Challenge expired. Start a new camera login.")
        neutral, response = request.files.get("neutral"), request.files.get("response")
        if neutral is None or response is None:
            raise ValueError("Both camera frames are required.")
        if sha256(neutral.read()).digest() != challenge.digest:
            raise ValueError("Starting frame changed. Start a new camera login.")
        neutral.stream.seek(0)
        with open_frame(neutral) as first, open_frame(response) as last:
            outcome = authenticate(challenge.name, first, response=last, direction=challenge.direction,
                                   gesture=challenge.gesture, pair_check=challenge.pair_check)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
        outcome = Outcome("invalid_challenge", ["Could not read the camera frames. Restart camera login."])
    except ValueError as error:
        outcome = Outcome("invalid_challenge", [str(error)])
    return result("Camera login", "challenge", challenge.kind if challenge else None, outcome, acquisition="camera",
                  direction=challenge.direction if challenge else None, source_unit=challenge.unit if challenge else None,
                  gesture=challenge.gesture if challenge else None, pair_check=bool(challenge and challenge.pair_check))


if __name__ == "__main__":
    app.run(debug=False)
