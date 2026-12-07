
import base64
import io

from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from enroll import MIN_PHOTOS, enroll_user
from liveness import new_challenge, verify_live
from verify import verify_user


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB upload limit
# Webcam frames are sent as text fields, which Flask caps at 500 KB by default
app.config["MAX_FORM_MEMORY_SIZE"] = 20 * 1024 * 1024


def decode_frame(data_url):
    # Webcam frames arrive as "data:image/jpeg;base64,...."
    if not data_url or "," not in data_url:
        raise ValueError("missing webcam frame")

    return Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1])))


@app.route("/")
def index():
    return render_template("index.html", min_photos=MIN_PHOTOS)


@app.route("/enroll", methods=["POST"])
def enroll():
    name = request.form.get("name", "")
    files = request.files.getlist("photos")

    try:
        images = [Image.open(file.stream) for file in files if file.filename]
        success, messages = enroll_user(name, images)
    except UnidentifiedImageError:
        success, messages = False, ["Error: one of the files is not an image."]
    except (ValueError, OSError) as error:
        success, messages = False, [f"Error: {error}"]

    return render_template(
        "result.html", title="Enrollment", success=success, messages=messages
    )


@app.route("/verify", methods=["POST"])
def verify():
    # Single-photo login (no liveness). Kept so we can run the Level 1
    # photo attack against it and compare with the live login.
    name = request.form.get("name", "")
    file = request.files.get("photo")

    try:
        if file is None or not file.filename:
            raise ValueError("please upload a photo")

        image = Image.open(file.stream)
        success, messages = verify_user(name, image)
    except UnidentifiedImageError:
        success, messages = False, ["Error: that file is not an image."]
    except (ValueError, OSError) as error:
        success, messages = False, [f"Error: {error}"]

    return render_template(
        "result.html", title="Photo Login", success=success, messages=messages
    )


@app.route("/challenge", methods=["POST"])
def challenge():
    try:
        return jsonify(new_challenge(request.form.get("name", "")))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400


@app.route("/verify_live", methods=["POST"])
def verify_live_route():
    name = request.form.get("name", "")
    token = request.form.get("token", "")

    try:
        straight = decode_frame(request.form.get("straight"))
        turned = decode_frame(request.form.get("turned"))
        success, messages, _ = verify_live(name, token, straight, turned)
    except UnidentifiedImageError:
        success, messages = False, ["Error: webcam frame is not an image."]
    except (ValueError, OSError) as error:
        success, messages = False, [f"Error: {error}"]

    return render_template(
        "result.html", title="Live Login", success=success, messages=messages
    )


# Test-photo capture for attack_tests.py. Saves the raw (unmirrored) webcam
# frame, exactly what the live login sees, into attacks/<folder>/<name>.jpg
CAPTURE_FOLDERS = {"genuine", "replay", "photo", "impostor", "deepfake"}


@app.route("/capture")
def capture_page():
    return render_template("capture.html")


@app.route("/capture", methods=["POST"])
def capture_save():
    folder = request.form.get("folder", "")
    name = request.form.get("name", "").strip().lower()

    if folder not in CAPTURE_FOLDERS or not name.isalnum():
        return jsonify({"error": "bad folder or file name"}), 400

    try:
        image = decode_frame(request.form.get("frame")).convert("RGB")
    except (ValueError, OSError, UnidentifiedImageError):
        return jsonify({"error": "bad webcam frame"}), 400

    path = Path("attacks") / folder / f"{name}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=95)

    return jsonify({"saved": str(path)})


if __name__ == "__main__":
    app.run(debug=False)
