"""Frozen localization and sensor-quality diagnostic. Only development camera A."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import tarfile

import cv2
import numpy as np

from research.phase6.observe import Sensor

ROOT = Path(".runtime")
PHOTOS = ROOT / "perceptual/muct/muct-a-jpg-v1.tar.gz"
MANUAL = ROOT / "phase2/muct-landmarks-v1.tar.gz"
PINS = {PHOTOS: "17567acbf244c6b3cb15382c268a1c581593b1a8b3f3a38fde08be1f2dac0414",
        MANUAL: "9b7042b7ace01176112fd45121f5fa4d39e89fd8cefcb6df67ae167cc9a7707d"}


class Recorder(Sensor):
    """Record the same coordinates used for alignment, without a second call."""
    def locate(self, image):
        self.face, status = super().locate(image)
        return self.face, status


def roster(archive):
    ids = [str(i) for i in range(200, 308)]
    people = sorted(ids, key=lambda s: sha256(("phase1b-split-v1:" + s).encode()).digest())[:54]
    selected = {}
    for m in archive:
        name = re.fullmatch(r"jpg/(i(\d{3})([tuv])a-[fm][gn])\.jpg", m.name)
        if name and name[2] in people:
            key = people.index(name[2]), "tuv".index(name[3])
            if key in selected or not m.isfile():
                raise ValueError("invalid development member")
            selected[key] = name[1].encode(), m
    return selected


def eyes(rows, allowed):
    fields = [f"{axis}{i:02d}".encode() for i in range(76) for axis in "xy"]
    if next(rows).rstrip().split(b",") != [b"name", b"tag", *fields]:
        raise ValueError("manual columns changed")
    seen = set()
    for row in rows:
        name = row[:row.index(b",")]
        if name not in allowed:
            continue
        if name in seen:
            raise ValueError("duplicate development annotation")
        seen.add(name)
        xy = row.rstrip().split(b",")[2:]
        pair = np.array([xy[62:64], xy[72:74]], dtype=float)
        if (pair == 0).all(axis=1).any():
            continue
        if not np.isfinite(pair).all() or pair[0, 0] >= pair[1, 0]:
            raise ValueError("unexpected pupil coordinates")
        yield allowed[name], pair


def errors(pred, ref):
    left, right = ref
    v, w = right - left, pred[1] - pred[0]
    d = np.linalg.norm(v)
    center = np.linalg.norm((pred - ref).mean(axis=0)) / d
    bias = np.linalg.norm(w) / d - 1
    tilt = np.degrees(np.arctan2(v[0]*w[1]-v[1]*w[0], v @ w))
    nme = np.linalg.norm(pred - ref, axis=1).mean() / d
    return center, abs(bias), bias, abs(tilt), nme


NAMES = ["center", "spacing", "spacing_bias", "tilt_deg", "eye_nme"]


def summary(e):
    people = np.isfinite(e[..., 0]).any(axis=1)
    if not people.any():
        return {"people": 0, "scored": 0}
    per_person = np.nanmean(e[people], axis=1)
    draws = np.random.default_rng(606).choice(per_person, size=(2000, len(per_person)), axis=0)
    ci = np.percentile(draws.mean(1), [2.5, 97.5], axis=0)
    stats = np.vstack((per_person.mean(0), ci)).T.tolist()
    return dict(people=int(people.sum()), scored=int(np.isfinite(e[..., 0]).sum()),
                mean_lo_hi=dict(zip(NAMES, stats)))


def run():
    for path, expected in PINS.items():
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("source checksum mismatch")
    cv2.setNumThreads(2)
    status = np.full((54, 3), "missing", dtype=object)
    pred = np.full((54, 3, 2, 2), np.nan)
    ref = np.full_like(pred, np.nan)
    q, confidence = np.full((2, 54, 3), np.nan)
    e = np.full((54, 3, len(NAMES)), np.nan)
    with tarfile.open(PHOTOS) as archive:
        selected = roster(archive)
        sensor = Recorder(ROOT / "phase6/models")
        for key, (_, member) in selected.items():
            data = np.frombuffer(archive.extractfile(member).read(), np.uint8)
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if bgr is None:
                status[key] = "decode"
                continue
            if bgr.shape != (640, 480, 3):
                raise ValueError("camera dimensions changed")
            status[key], val, _ = sensor.read(bgr)
            if val is not None:
                pred[key] = sensor.face[4:8].reshape(2, 2)
                q[key], confidence[key] = val[-9], val[-4]
    with tarfile.open(MANUAL) as archive:
        allowed = {name: key for key, (name, _) in selected.items()}
        with archive.extractfile("muct-landmarks/muct76-opencv.csv") as rows:
            for key, pair in eyes(rows, allowed):
                if (pair < 0).any() or (pair >= [480, 640]).any():
                    raise ValueError("manual pair outside frame")
                ref[key] = pair
                if status[key] == "ok":
                    e[key] = errors(pred[key], pair)
    lamps = {}
    for i, lamp in enumerate("tuv"):
        lamps[lamp] = dict(scheduled=54, status=Counter(status[:, i]),
                           manual_pairs=int(np.isfinite(ref[:, i, 0, 0]).sum()),
                           **summary(e[:, i:i+1]))
    bins = []
    for lo, hi in [(0, .7), (.7, .85), (.85, .95), (.95, np.inf)]:
        use = (q >= lo) & (q < hi) & np.isfinite(e[..., -1])
        row = dict(lower=lo, scored=int(use.sum()), people=int(use.any(1).sum()))
        if use.any():
            row.update(mean_q=float(q[use].mean()), mean_conf=float(confidence[use].mean()),
                       within_5pct=int((e[use, -1] <= .05).sum()), mean_eye_nme=float(e[use, -1].mean()))
        bins.append(row)
    return dict(lamps=lamps, pooled=summary(e), quality=bins,
                paired_minus_t={lamp: summary(e[:, i:i+1] - e[:, :1]) for i, lamp in enumerate("uv", 1)})


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
