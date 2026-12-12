"""One supervised attempt in a short-lived process. Only replay measurements leave."""
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys

from PIL import Image


ROOT = Path(".runtime/phase7")
HEADS = ROOT.parent / "phase7_time"
PINS = {
    "config.json": "5aa0489a159652f4b91b46427e2c1aca3acbc9ff73e14e0b3807521bff675c19",
    "final-integrated-17.pt": "2d3e0560e30db5a50b8a3773ad92fee3a836d095ea48c4a75417c9db12c438a5",
    "final-integrated-41.pt": "362ed81bb4ccb8bf8086ee688bb82029ebc69f975d0ce771ee91a5e865e55d92",
    "final-integrated-83.pt": "463ac3b5bce6d3d4fcc821ac75014f57156239e2c282d77b9a437d90ff6dcae6",
}
PERIOD = 26
STEP = 240
PREFIX = "data:image/jpeg;base64,"
SETUP = "Check the optional preview setup in docs/PHASE8.md, then restart the station."


class Invalid(Exception):
    """Safe operator message, never derived from client data."""


def verify(check=False):
    # Fail fast on a public checkout, before loading the optional native libraries.
    verify_files(HEADS, PINS)
    try:
        import cv2
    except (ImportError, OSError) as exc:
        raise Invalid("Install the OpenCV headless wheel for this computer. See docs/PHASE8.md.") from exc
    if cv2.__version__ != "4.11.0":
        raise Invalid("Install opencv-python-headless 4.11.0.86 for this computer. See docs/PHASE8.md.")
    import torch
    from research.phase6.observe import LOCK
    from research.phase7.sense import Measure
    from research.phase7_time.model import load

    verify_files(ROOT / "models", LOCK)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    if check:
        Measure(ROOT / "models")
        load(HEADS)
    return json.loads((HEADS / "config.json").read_text())["threshold"]


def verify_files(directory, pins):
    for name, digest in pins.items():
        path = directory / name
        if not path.is_file():
            raise Invalid(f"The research preview needs {path}. Restore the authorized preview files. See docs/PHASE8.md.")
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise Invalid(f"Verification failed for {path}. Restore the verified file and restart.")


def decode(url):
    """Bound bytes and dimensions before decoding the JPEG raster."""
    import numpy as np
    if not isinstance(url, str) or len(url) > 1024**2 or not url.startswith(PREFIX):
        return None
    try:
        raw = b64decode(url[len(PREFIX):], validate=True)
        with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
            if not (32 <= image.width <= 640 and 32 <= image.height <= 480):
                return None
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
        return None


def validate(body):
    bad = Invalid("Invalid sequence. Clear and capture a new attempt.")
    if not isinstance(body, dict) or set(body) != {"refs", "slots"}:
        raise bad
    refs, slots = body["refs"], body["slots"]
    if not isinstance(refs, list) or len(refs) != 3 or not isinstance(slots, list) or not 1 <= len(slots) <= PERIOD:
        raise bad
    for i, slot in enumerate(slots):
        if not isinstance(slot, dict) or set(slot) != {"image", "ms"}:
            raise bad
        ms = slot["ms"]
        if type(ms) is not int or not i * STEP <= ms < (i + 1) * STEP:
            raise bad
        if slot["image"] is None and ms != i * STEP:
            raise bad


def compare(rows, measurements):
    """Phase 7 controls and cutoffs from results/phase7_time/study.json."""
    import numpy as np
    from research.phase7_time.batch import baselines
    from .quantum import comparison
    refs = np.stack(measurements[:3])[None]
    history = np.full((len(rows), refs.shape[-1]), np.nan, dtype=refs.dtype)
    for i, row in enumerate(rows):
        row["alone"] = row["reset"] = None
        if row["stage"] == "ok":
            history[i] = measurements[i + 3]
            row["quantum"] = comparison(refs[0, :, :128], history[i, :128])
            scores, _ = baselines(refs, history[:i + 1])
            row["alone"] = float(scores["current"][0]) >= 0.30698266625404363
            row["reset"] = float(scores["fixed"][0]) >= 0.2824180126190186


def run(body, cut):
    from research.phase7.rgb import observe
    validate(body)
    refs = [decode(item) for item in body["refs"]]
    slots = body["slots"]
    seen = {sha256(x).digest() for x in refs if x is not None}
    if len(seen) != 3:
        raise Invalid("Take three different, clear reference pictures.")
    gaps = {}

    def release(i):
        url = slots[i]["image"]
        image = decode(url)
        if image is None:
            gaps[i] = "missing" if url is None else "invalid"
            return None
        key = sha256(image).digest()
        if key in seen:
            gaps[i] = "duplicate"
            return None
        seen.add(key)
        return image

    calls = [lambda i=i: release(i) for i in range(len(slots))]
    measurements = []
    accepted, trace = observe(refs, calls, period=PERIOD, on_measurement=measurements.append)
    if accepted != ["ok"] * 3:
        raise Invalid("A reference was unusable. Retake all three with one clear face in each.")
    rows = []
    for i, item in enumerate(trace):
        stage = gaps.get(i, item["stage"])
        if item["status"] == "duplicate":
            stage = "duplicate"
        if stage == "ok" and (item["status"] != "ok" or item["current"] is None):
            stage = "invalid"
        row = dict(ms=slots[i]["ms"], stage=stage, earlier=item["earlier"], expected=item["expected"])
        for field in ("observed", "retain", "score", "current"):
            row[field] = item[field] if stage == "ok" else None
        rows.append(row)
    compare(rows, measurements)
    return dict(cut=cut, rows=rows)


def main():
    check = sys.argv[1:] == ["--check"]
    try:
        cut = verify(check)
        if check:
            print("YuNet, SFace, corrected Phase 7 heads and configuration verified.")
            return
        print(json.dumps(run(json.load(sys.stdin), cut), allow_nan=False))
        return
    except Invalid as exc:
        message = str(exc)
    except Exception:
        message = SETUP if check else "Observer unavailable. Run the preview preflight and restart."
    print(message if check else json.dumps(dict(error=message)))
    if check:
        sys.exit(1)


if __name__ == "__main__":
    if sys.platform == "darwin":
        # The macOS spawn path may inherit Werkzeug's listening socket. Keep
        # only the three pipes before loading models or observing an attempt.
        os.closerange(3, os.sysconf("SC_OPEN_MAX"))
    main()
