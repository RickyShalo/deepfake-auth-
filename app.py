import os
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import atan2, degrees, hypot
from re import fullmatch
from secrets import choice, token_hex
from threading import Lock
from time import monotonic

from flask import Flask, abort, jsonify, make_response, render_template, request, session
from PIL import Image, UnidentifiedImageError

from detector_runtime import selected_detector
from enroll import MIN_PHOTOS, enroll_outcome
from explanation import explain
from face_utils import FACE_CONFIDENCE, clean_name, head_yaw, mtcnn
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
pose_lock = Lock()


@app.context_processor
def interface_labels():
    return dict(trial_station=app.config["TRIAL_STATION"], gesture=app.config["CHALLENGE_MODE"],
                pair_check=app.config["PAIR_CHECK"], detector_label="Community Forensics ViT-S"
                if selected_detector() == "community" else "Incumbent ViT (research fallback)")


def result(title, route, kind, outcome, *, binding=None, retry_alias="", **context):
    # An optional ledger write happens after the decision (and any enrollment).
    # Do not lose the result or report an unconfirmed trial as recorded.
    recording_error = False
    try:
        trial_id = record(kind, route, selected_detector(), outcome, **context)
    except OSError:
        trial_id = None
        recording_error = True
    evidence = explain(route, outcome, binding=binding, direction=context.get("direction"),
                       gesture=context.get("gesture"), pair_check=context.get("pair_check"))
    response = make_response(render_template("result.html", title=title, route=route, outcome=outcome,
                                             retry_alias=retry_alias,
                                             evidence=evidence, trial_id=trial_id, recording_error=recording_error))
    response.cache_control.no_store = True
    return response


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
    try:
        records = load_trials()
        unavailable = read_notes(trial_log_path().with_name("availability.json"))
    except (OSError, ValueError):
        abort(503, description="Private checklist unavailable. Check the local trial records and storage.")
    steps = []
    for kind, route, acquisition, unit, target, title in STEPS:
        rows = [r for r in records if completed_attempt(r) and matches_condition(r, kind, route, acquisition)]
        steps.append(dict(title=title, kind=kind, route=route, acquisition=acquisition, unit=unit,
                          target=target, completed=len(rows), unavailable=unavailable.get(kind)))
    response = make_response(render_template("trials.html", steps=steps))
    response.cache_control.no_store = True
    return response


@app.get("/")
def index():
    return render_template("index.html", min_photos=MIN_PHOTOS)


@app.post("/camera/pose")
def camera_pose():
    """Temporary framing advice only. Never read or update a login challenge."""
    def reply(state, status=200, **values):
        response = jsonify(state=state, **values)
        response.cache_control.no_store = True
        return response, status

    if (request.remote_addr not in {"127.0.0.1", "::1"}
            or not fullmatch(r"(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?", request.host)
            or request.headers.get("Origin") != request.host_url.rstrip("/")
            or request.headers.get("X-Camera-Guide") != "1"):
        return reply("unavailable", 403)
    if request.mimetype != "image/jpeg":
        return reply("unavailable", 415)
    if not request.content_length:
        return reply("unavailable", 400)
    if request.content_length > 256 * 1024:
        return reply("unavailable", 413)

    # Raw bytes stay in memory. Reject oversized frames before decoding pixels.
    try:
        with Image.open(BytesIO(request.get_data(cache=False)), formats=["JPEG"]) as source:
            width, height = source.size
            if max(width, height) > 480:
                return reply("unavailable", 413)
            image = source.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        return reply("unavailable", 400)

    # Drop competing previews rather than queue up stale measurements.
    if not pose_lock.acquire(blocking=False):
        return reply("unavailable", 429)
    try:
        if min(width, height) < mtcnn.min_face_size:
            return reply("missing")
        boxes, confidence, landmarks = mtcnn.detect(image, landmarks=True)
        if boxes is None:
            return reply("missing")
        if not all(0 <= p <= 1 for p in confidence):
            return reply("unavailable", 503)
        faces = landmarks[confidence >= FACE_CONFIDENCE]
        if len(faces) != 1:
            return reply("multiple" if len(faces) else "missing")
        left, right, nose = faces[0][:3]
        if not all(0 <= x <= width and 0 <= y <= height for x, y in (left, right, nose)):
            return reply("missing")
        dx, dy = right - left
        span = hypot(dx, dy)
        if span < 1:
            return reply("missing")
        return reply("ok", x=float(left[0] + right[0]) / (2 * width),
                     y=float(left[1] + right[1]) / (2 * height), span=span / width,
                     roll=degrees(atan2(dy, dx)), yaw=head_yaw(faces[0]))
    except (RuntimeError, OSError, ValueError, TypeError, IndexError):
        return reply("unavailable", 503)
    finally:
        pose_lock.release()


def release_after_use(images):
    # Validate all headers first, but keep only the current decoded source in memory.
    for image in images:
        yield image
        image.close()


@app.post("/enroll")
def enroll():
    files = [f for f in request.files.getlist("photos") if f.filename]
    try:
        if len(files) > 32:
            raise ValueError("Choose at most 32 photos for one enrollment.")
        with ExitStack() as stack:
            images = [stack.enter_context(open_frame(f)) for f in files]
            outcome = enroll_outcome(request.form.get("name", ""), release_after_use(images))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
        outcome = Outcome("invalid_input", ["Could not read the enrollment images. Choose supported images within the size limit."])
    except ValueError as error:
        outcome = Outcome("invalid_input", [str(error)])
    return result("Enrollment", "enroll", request.form.get("trial"), outcome,
                  retry_alias=request.form.get("name", "") if outcome.passed else "")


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


@app.route("/liveness", methods=["GET", "POST"])
def liveness():
    # A one-click handoff from a result, without putting the alias in history or storage.
    alias = request.form.get("name", "") if request.method == "POST" else ""
    response = make_response(render_template("liveness.html", alias=alias))
    response.cache_control.no_store = True
    return response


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
    binding = "failed"
    try:
        if not challenge or monotonic() > challenge.expires:
            raise ValueError("Challenge expired. Start a new camera login.")
        neutral, response = request.files.get("neutral"), request.files.get("response")
        if neutral is None or response is None:
            binding = "insufficient"
            raise ValueError("Both camera frames are required.")
        if sha256(neutral.read()).digest() != challenge.digest:
            raise ValueError("Starting frame changed. Start a new camera login.")
        binding = "passed"
        neutral.stream.seek(0)
        with open_frame(neutral) as first, open_frame(response) as last:
            outcome = authenticate(challenge.name, first, response=last, direction=challenge.direction,
                                   gesture=challenge.gesture, pair_check=challenge.pair_check)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
        outcome = Outcome("invalid_challenge", ["Could not read the camera frames. Restart camera login."])
    except ValueError as error:
        outcome = Outcome("invalid_challenge", [str(error)])
    return result("Camera login", "challenge", challenge.kind if challenge else None, outcome, binding=binding, acquisition="camera",
                  retry_alias=challenge.name if challenge else "",
                  direction=challenge.direction if challenge else None, source_unit=challenge.unit if challenge else None,
                  gesture=challenge.gesture if challenge else None, pair_check=bool(challenge and challenge.pair_check))


if __name__ == "__main__":
    app.run(debug=False)
