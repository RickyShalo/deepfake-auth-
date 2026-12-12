"""Compare published manual MUCT landmarks with MTCNN on the existing development panel."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile

import numpy as np
from PIL import Image
import torch

from research.perceptual.cohort import partition
from research.perceptual.encoder import models
from research.perceptual.review_muct import ARCHIVE, ARCHIVE_SHA
from research.temporal.physical import ROOT, mouth_shape

LABEL_ARCHIVE = ROOT / ".runtime/phase2/muct-landmarks-v1.tar.gz"
LABEL_SHA = "9b7042b7ace01176112fd45121f5fa4d39e89fd8cefcb6df67ae167cc9a7707d"
INDICES = [31, 36, 67, 48, 54]
GEOMETRY = ["roll_degrees", "mouth_width_intereye", "mouth_height_intereye"]
POINTS = ["image_left_pupil", "image_right_pupil", "nose_tip", "image_left_cheilion",
          "image_right_cheilion"]


def annotations(source, names):
    labels = {}
    with tarfile.open(source, "r:gz") as archive:
        with archive.extractfile("muct-landmarks/muct76-opencv.csv") as rows:
            columns = next(rows).rstrip().split(b",")
            columns_expected = [f"{axis}{i:02d}".encode() for i in range(76) for axis in "xy"]
            if columns != [b"name", b"tag", *columns_expected]:
                raise ValueError("unexpected annotation coordinate columns")
            for row in rows:
                name, _, rest = row.partition(b",")
                if name not in names:
                    continue
                if name in labels:
                    raise ValueError("duplicate scheduled development annotation")
                coords = np.fromstring(rest.partition(b",")[2].decode("ascii"), sep=",")
                if coords.size != 152 or not np.isfinite(coords).all():
                    raise ValueError("invalid development annotation")
                subset = coords.reshape(76, 2)[INDICES].copy()
                subset[(subset == 0).all(axis=1)] = np.nan
                labels[name] = subset
    if set(labels) != names:
        raise ValueError("annotation count differs from development camera schedule")
    return labels


def physical_features(points):
    if points is None or not np.isfinite(points).all():
        return np.full(3, np.nan)
    eye = points[1] - points[0]
    mouth = mouth_shape(points)
    if mouth is None:
        return np.full(3, np.nan)
    return np.r_[np.degrees(np.arctan2(eye[1], eye[0])), mouth]


def stats(values):
    """Person means for equal weighting; descriptive quantiles across finite observations."""
    values = np.asarray(values, dtype=float)
    supported = np.isfinite(values)
    counts = supported.sum(axis=1)
    means = np.nansum(values, axis=1)[counts > 0] / counts[counts > 0]
    if not len(means):
        return dict(n=0, participants=0)
    draws = np.random.default_rng(2082).choice(means, (2000, len(means)))
    return dict(n=int(supported.sum()), participants=len(means), person_mean=float(means.mean()),
                ci95=np.percentile(draws.mean(axis=1), [2.5, 97.5]).tolist(),
                pooled_median_p95=np.percentile(values[supported], [50, 95]).tolist())


def main():
    for file, expected in [(ARCHIVE, ARCHIVE_SHA), (LABEL_ARCHIVE, LABEL_SHA)]:
        if sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError("pinned publisher archive differs")
    people = sorted(partition([str(i) for i in range(200, 308)])["development"])
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        scheduled = {}
        for member in archive.getmembers():
            match = re.fullmatch(r"jpg/(i(\d{3})([tuv])a-[fm][gn])\.jpg", member.name)
            if match and match[2] in people:
                key = (people.index(match[2]), "tuv".index(match[3]))
                if key in scheduled:
                    raise ValueError("duplicate scheduled photograph")
                scheduled[key] = (member, match[1].encode())
        if len(scheduled) != 162:
            raise ValueError("unexpected camera-A schedule")
        labels = annotations(LABEL_ARCHIVE, {name for _, name in scheduled.values()})
        detector, _ = models()
        torch.set_num_threads(2)
        manual = np.full((len(people), 3, 5, 2), np.nan)
        estimated = np.full_like(manual, np.nan)
        reasons = {lamp: Counter() for lamp in "tuv"}
        for (person, lamp), (member, name) in scheduled.items():
            manual[person, lamp] = labels[name]
            with Image.open(BytesIO(archive.extractfile(member).read())) as image:
                width, height = image.size
                points = labels[name]
                finite = points[np.isfinite(points).all(axis=1)]
                if np.any(finite < 0) or np.any(finite >= [width, height]):
                    raise ValueError("manual coordinates outside image")
                if points[0, 0] >= points[1, 0] or points[3, 0] >= points[4, 0]:
                    raise ValueError("manual anatomical side / image-x mapping differs")
                with torch.inference_mode():
                    boxes, probs, detected = detector.detect(image, landmarks=True)
            good = [] if boxes is None else np.flatnonzero(probs >= .95)
            if len(good) == 1:
                estimated[person, lamp] = detected[good[0]]
                reason = "ok"
            elif boxes is None:
                reason = "no_face"
            else:
                reason = "multiple_faces" if len(good) else "low_confidence"
            reasons["tuv"[lamp]][reason] += 1

    ipd = np.linalg.norm(manual[:, :, 1] - manual[:, :, 0], axis=-1)
    errors = np.linalg.norm(estimated-manual, axis=-1) / np.where(ipd > 0, ipd, np.nan)[:, :, None]
    report = dict(source="MUCT camera A t,u,v, original Phase 1B development only",
                  manual_archive_sha256=LABEL_SHA, manual_git_blob="7c3365300f9d0cd6f47421958b3012bf791502cb",
                  participants=len(people), sittings=len(people), scheduled_photos=162,
                  vision_status=reasons, manual_zero_pairs=int(np.isnan(manual[...,0]).sum()),
                  scheduled_points=int(np.prod(errors.shape)), scorable_points=int(np.isfinite(errors).sum()),
                  point_nme={k: stats(errors[..., i]) for i,k in enumerate(POINTS)},
                  five_point_nme=stats(errors.mean(axis=-1)), geometry={})
    manual_features, estimates = [
        np.array([[physical_features(frame) for frame in person] for person in data])
        for data in [manual, estimated]]
    for i, name in enumerate(GEOMETRY):
        m, e = manual_features[...,i], estimates[...,i]
        dm, de = m[:,1:]-m[:,:1], e[:,1:]-e[:,:1]
        # Missing detection stays unavailable in every matched comparison.
        dm = np.where(np.isfinite(de), dm, np.nan)
        if i == 0:
            dm, de = ((v+180) % 360 - 180 for v in [dm, de])
        report["geometry"][name] = dict(
            static_mae=stats(abs(e-m)), signed_static_bias=stats(e-m),
            estimated_absolute_change=stats(abs(de)), manual_absolute_change=stats(abs(dm)),
            signed_change_mae=stats(abs(de-dm)),
            change_mae_minus_zero_change_baseline=stats(abs(de-dm)-abs(dm)))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
