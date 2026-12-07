
import os
from hashlib import sha256
from secrets import choice, token_hex
from threading import Lock
from time import monotonic

from flask import abort, Flask, jsonify, render_template, request, session
from PIL import Image, UnidentifiedImageError

from detector_runtime import selected_detector
from trial_log import KINDS, STEPS, completed_attempt, load_trials, matches_condition, read_notes, record, trial_log_path
from enroll import MIN_PHOTOS, enroll_user
from face_utils import clean_name
from verify import verify_challenge, verify_user


app = Flask(__name__, static_folder="statics", static_url_path="/static")
app.secret_key = token_hex(32)
app.config["TRIAL_STATION"] = os.environ.get("DFA_TRIAL_STATION") == "1"
challenges = {}
challenge_lock = Lock()
app.config["MAX_CONTENT_LENGTH"] = 52 * 1024 * 1024  # Two native PNG captures plus multipart overhead


@app.context_processor
def detector_label():
    return {"trial_station": app.config["TRIAL_STATION"], "detector_label": "Experimental Community Forensics" if selected_detector() == "community"
            else "Incumbent ViT (research fallback)"}


def result(title, route, kind, success, messages, frames, reason, direction=None, unit=None, acquisition=None):
    trial_id = record(kind, route, selected_detector(), success, reason, frames, direction, unit, acquisition)
    return render_template("result.html", title=title, success=success, messages=messages, trial_id=trial_id)


def recording_choice():
    kind = request.form.get("trial")
    if not app.config["TRIAL_STATION"]:
        return kind, None
    unit = request.form.get("source_unit", "")
    if (kind not in KINDS or request.form.get("opt_in") != "yes"
            or not unit.isascii() or not unit.isdecimal() or not 1 <= int(unit) <= 99):
        abort(400, description="Choose a trial type and source number, then explicitly opt in to local recording.")
    return kind, int(unit)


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


@app.route("/")
def index():
    return render_template("index.html", min_photos=MIN_PHOTOS)


@app.route("/enroll", methods=["POST"])
def enroll():
    name = request.form.get("name", "")
    files = request.files.getlist("photos")
    frames = []
    reason = "invalid_input"

    try:
        images = [Image.open(file.stream) for file in files if file.filename]
        success, messages = enroll_user(name, images, evidence=frames)
        reason = "enrolled" if success else ("insufficient_accepted" if frames else "enrollment_rejected")
    except UnidentifiedImageError:
        success, messages = False, ["Error: one of the files is not an image."]
    except (ValueError, OSError) as error:
        success, messages = False, [f"Error: {error}"]

    return result("Enrollment", "enroll", request.form.get("trial"), success, messages, frames, reason)


@app.route("/verify", methods=["POST"])
def verify():
    kind, unit = recording_choice()
    acquisition = "camera" if request.form.get("capture_mode") == "camera" else "upload"
    name = request.form.get("name", "")
    file = request.files.get("photo")
    frames = []
    reason = "invalid_input"

    try:
        if file is None or not file.filename:
            raise ValueError("please upload a photo")

        image = Image.open(file.stream)
        success, messages = verify_user(name, image, evidence=frames)
        reason = frames[-1]["reason"]
    except UnidentifiedImageError:
        success, messages = False, ["Error: that file is not an image."]
    except (ValueError, OSError) as error:
        success, messages = False, [f"Error: {error}"]

    return result("Login", "photo", kind, success, messages, frames, reason, unit=unit, acquisition=acquisition)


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
    digest = sha256(neutral.read()).digest()
    direction = choice(("left", "right"))
    challenge_id = token_hex(16)
    kind, unit = recording_choice()
    now = monotonic()
    with challenge_lock:
        for key in [key for key, value in challenges.items() if value[2] < now]:
            del challenges[key]
        challenges.pop(session.get("challenge"), None)
        challenges[challenge_id] = (name, direction, now + 45, digest, kind if kind in KINDS else None, unit)
    session["challenge"] = challenge_id
    return jsonify(direction=direction)


@app.post("/liveness/verify")
def finish_challenge():
    with challenge_lock:
        challenge = challenges.pop(session.pop("challenge", None), None)
    frames = []
    reason = "invalid_challenge"
    try:
        if not challenge or monotonic() > challenge[2]:
            raise ValueError("Challenge expired. Start a new camera login.")
        neutral = request.files.get("neutral")
        response = request.files.get("response")
        if neutral is None or response is None:
            raise ValueError("Both camera frames are required.")
        if sha256(neutral.read()).digest() != challenge[3]:
            raise ValueError("Starting frame changed. Start a new camera login.")
        neutral.stream.seek(0)
        with Image.open(neutral.stream) as first, Image.open(response.stream) as last:
            success, messages = verify_challenge(challenge[0], first, last, challenge[1], evidence=frames)
            reason = "accepted" if success else frames[-1]["reason"]
            if not success and reason == "accepted":
                reason = "motion"
    except (ValueError, OSError) as error:
        success, messages = False, [str(error)]
    return result("Camera login", "challenge", challenge[4] if challenge else None, success, messages,
                  frames, reason, challenge[1] if challenge else None, challenge[5] if challenge else None, "camera")


if __name__ == "__main__":
    app.run(debug=False)
