"""Offline classroom defaults and isolated staging of the portable login."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
ENV = dict(DFA_DETECTOR="community", DFA_DEVICE="cpu", DFA_TRIAL_STATION="0",
           DFA_CHALLENGE_MODE="roll", DFA_CROSS_FRAME_IDENTITY="0", HF_HUB_OFFLINE="1",
           TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")

# Explicit source and public model lists keep incidental files out of test copies.
APP = (
    "app.py", "enroll.py", "verify.py", "outcome.py", "detector_runtime.py", "face_utils.py",
    "trial_log.py", "explanation.py", "results/development/locked.json", "results/validation/weights.json",
    "templates/base.html", "templates/index.html", "templates/liveness.html", "templates/observer.html",
    "templates/pose_guide.html", "templates/result.html", "templates/trial_kind.html", "templates/trials.html",
    "statics/liveness.js", "statics/observer.css", "statics/observer.js", "statics/pose.js",
    "statics/scan.svg", "statics/style.css", "statics/uploads.js",
)
MODELS = ("config.json", "preprocessor_config.json", "model.safetensors")


@contextmanager
def isolated():
    """Stage the current app and default detector without Git or test photos."""
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        digest = sha256()
        for name in sorted(APP):
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            data = (ROOT / name).read_bytes()
            path.write_bytes(data)
            digest.update(name.encode() + b"\0" + sha256(data).digest())
        directory = Path(".runtime/development/community")
        (dest / directory).mkdir(parents=True)
        for name in MODELS:
            source = (ROOT / directory / name).resolve(strict=True)
            path = dest / directory / name
            try:
                path.symlink_to(source)
            except OSError:
                # Windows can restrict symlink creation for unprivileged users.
                shutil.copyfile(source, path)
        yield dest, digest.hexdigest()
