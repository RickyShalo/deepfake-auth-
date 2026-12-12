"""Read a fixed schedule of original development frames. Private arrays stay below .runtime."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter
import resource

import numpy as np
from PIL import Image
import torch

from research.perceptual.cohort import partition
from research.perceptual.encoder import models
from research.view_memory.acquire import CLIPS, ROOT, digest, inventory, members
from research.view_memory.fetch import open_archive

PRIVATE = ROOT / ".runtime/phase2/development-v1"
SOURCE_LOCK = ROOT / "results/view-memory/development-lock.json"
OBS = ROOT / ".runtime/view_memory/development/observations.npz"
OFFSETS = np.arange(80) * 2


def roster():
    lock = json.loads(SOURCE_LOCK.read_bytes())
    if lock["stage"] != "development" or digest(OBS) != lock["observations_sha256"]:
        raise ValueError("development source lock mismatch")
    entries = inventory()
    with np.load(OBS, allow_pickle=False) as archive:
        people = list(map(str, archive["people"]))
    if len(people) != 21 or set(people) != partition(entries)["development"]:
        raise ValueError("unexpected development population")
    return sorted(people, key=lambda p: sha256(("phase2-v1:" + p).encode()).hexdigest()), entries


def schedule(frames):
    by_number = dict(frames)
    first = min(by_number, default=0)
    return [by_number.get(first + int(offset)) for offset in OFFSETS]


def observation(image, detector):
    boxes, probs, points = detector.detect(image, landmarks=True)
    if boxes is None:
        return "no_face", None
    eligible = np.flatnonzero(probs >= .95)
    if len(eligible) != 1:
        return ("multiple_faces" if len(eligible) else "low_confidence"), None
    j = eligible[0]
    p, box = np.asarray(points[j], float), np.asarray(boxes[j], float)
    if p.shape != (5, 2) or box.shape != (4,) or not np.isfinite(p).all() or not np.isfinite(box).all():
        return "invalid_geometry", None
    eye = p[1] - p[0]
    distance = np.linalg.norm(eye)
    if distance < 1:
        return "invalid_geometry", None
    yaw = (p[2, 0] - p[:2, 0].mean()) / distance
    # Pixel centers for the 2:1 resized RGB. Box edges instead use scale alone.
    return "ok", ((p + .5) / 2 - .5, box / 2, yaw, np.degrees(np.arctan2(eye[1], eye[0])), float(probs[j]))


def measure(archive, names, detector):
    n = len(names)
    arrays = dict(rgb=np.zeros((n, 192, 256, 3), np.uint8),
                  image_valid=np.zeros(n, bool), times=OFFSETS / 25.,
                  status=np.full(n, "missing_member", dtype="U24"),
                  points=np.full((n, 5, 2), np.nan), boxes=np.full((n, 4), np.nan),
                  yaw=np.full(n, np.nan), roll=np.full(n, np.nan), confidence=np.full(n, np.nan))
    hashes, ms = [], []
    for i, name in enumerate(names):
        hashes.append(None)
        if name is None:
            continue
        try:
            raw = archive.read(name)
        except KeyError:
            arrays["status"][i] = "unavailable_cached_bytes"
            continue
        hashes[i] = sha256(raw).hexdigest()
        try:
            with Image.open(BytesIO(raw)) as image:
                if image.size != (512, 384) or image.mode != "RGB":
                    raise ValueError("publisher format differs from registered camera")
                image.load()
                arrays["rgb"][i] = image.resize((256, 192), Image.Resampling.BOX)
                arrays["image_valid"][i] = True
                start = perf_counter()
                status, measures = observation(image, detector)
                ms.append(1000 * (perf_counter() - start))
        except OSError:
            arrays["status"][i] = "decode_failure"
            continue
        arrays["status"][i] = status
        if measures is not None:
            for key, value in zip(("points", "boxes", "yaw", "roll", "confidence"), measures):
                arrays[key][i] = value
    return arrays, hashes, ms


def receipt(path):
    info = json.loads((path / "receipt.json").read_bytes())
    if info["npz_sha256"] != digest(path / "data.npz"):
        raise ValueError("private observation cache changed")
    return info


def clips(role=None, fields=None):
    if role not in (None, "calibration", "assessment"):
        raise ValueError("unknown development role")
    complete = json.loads((PRIVATE / "complete.json").read_bytes())
    if complete["development_lock"] != digest(SOURCE_LOCK):
        raise ValueError("development registration changed")
    for p in range(21):
        if (role == "calibration" and p >= 7) or (role == "assessment" and p < 7):
            continue
        for visit in range(3):
            folder = PRIVATE / f"{p:02d}-{visit}"
            if digest(folder / "receipt.json") != complete["receipts"][folder.name]:
                raise ValueError("clip receipt differs from completed schedule")
            receipt(folder)
            with np.load(folder / "data.npz", allow_pickle=False) as archive:
                yield p, visit, {k: archive[k] for k in (archive.files if fields is None else fields)}


@torch.inference_mode()
def main():
    os.umask(0o077)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    detector, _ = models()
    people, entries = roster()
    counts, all_ms, receipts, seen = Counter(), [], {}, set()
    duplicate = 0
    started = perf_counter()
    for p, person in enumerate(people):
        with open_archive(entries[person]) as archive:
            for visit, clip in enumerate(CLIPS):
                folder = PRIVATE / f"{p:02d}-{visit}"
                config = [digest(Path(__file__)), digest(SOURCE_LOCK), entries[person]["checksum"], clip]
                if not folder.exists():
                    frames = members(archive.namelist(), person, clip)
                    arrays, hashes, ms = measure(archive, schedule(frames), detector)
                    with TemporaryDirectory(dir=PRIVATE) as temporary:
                        work = Path(temporary) / "clip"
                        work.mkdir()
                        np.savez_compressed(work / "data.npz", **arrays)
                        info = dict(config=config, npz_sha256=digest(work / "data.npz"), hashes=hashes,
                                    detect_ms=ms, status=dict(Counter(arrays["status"])))
                        (work / "receipt.json").write_text(json.dumps(info))
                        work.rename(folder)
                info = receipt(folder)
                if info["config"] != config:
                    raise ValueError("cached source configuration mismatch")
                receipts[folder.name] = digest(folder / "receipt.json")
                counts.update(info["status"])
                all_ms.extend(info["detect_ms"])
                for h in info["hashes"]:
                    if h is not None:
                        duplicate += h in seen
                        seen.add(h)
        print(f"Verified development rotations {p + 1}/21", flush=True)
    manifest = json.dumps(dict(development_lock=digest(SOURCE_LOCK), receipts=receipts))
    (PRIVATE / "complete.tmp").write_text(manifest)
    (PRIVATE / "complete.tmp").replace(PRIVATE / "complete.json")
    public = dict(source="VidTIMIT original development rotations", participants=21, visits=63,
                  calibration_people=7, assessment_people=14, scheduled=5040, slot_ms=80, status=counts,
                  repeated_jpeg_hashes=duplicate, camera_pixels=[512, 384], analysis_pixels=[256, 192],
                  peak_rss_bytes_macos=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  full_run_or_cache_verify_seconds=perf_counter()-started, cpu_platform=platform.machine(),
                  torch_threads=4, detector_ms_median_p95=np.percentile(all_ms, [50,95]).tolist(),
                  cache_npz_bytes=sum(f.stat().st_size for f in PRIVATE.glob("*/data.npz")),
                  private_manifest_sha256=digest(PRIVATE / "complete.json"))
    path = ROOT / "results/phase2/source.json"
    if not path.exists():
        path.write_text(json.dumps(public, indent=2) + "\n")


if __name__ == "__main__":
    main()
