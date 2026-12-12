"""Select horizontal views using landmarks only, then encode them once for every memory rule."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
from importlib.metadata import version
from io import BytesIO
import json
from math import atan2, ceil, hypot, isfinite
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from facenet_pytorch import extract_face, fixed_image_standardization

from research.perceptual.cohort import partition
from research.perceptual.encoder import models
from research.view_memory import fetch
from research.view_memory.fetch import ARCHIVES, RECORD_SHA, ROOT, SOURCE, verify

PRIVATE = ARCHIVES.parent
PROBES = np.arange(-4, 5) * .075
GALLERY = PROBES[::2]
TOLERANCE = .0375
CLIPS = ("head", "head2", "head3")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def inventory():
    metadata = (SOURCE / "zenodo-record.json").read_bytes()
    if sha256(metadata).hexdigest() != RECORD_SHA:
        raise ValueError("unexpected VidTIMIT release")
    files = json.loads(metadata)["files"]
    verify(SOURCE / "vidtimit_documentation.pdf", next(f for f in files if f["key"].endswith(".pdf")))
    return {Path(f["key"]).stem: f for f in files if f["key"].endswith(".zip")}


def configuration():
    paths = ("docs/VIEW_MEMORY_PROTOCOL.md", "research/view_memory/acquire.py", "research/view_memory/fetch.py",
             "research/perceptual/encoder.py", "research/perceptual/cohort.py",
             "results/validation/weights.json", "demo/rejected_fake.png")
    return dict(files={p: digest(ROOT / p) for p in paths}, release_index_sha256=RECORD_SHA,
                packages={p: version(p) for p in ("torch", "facenet-pytorch", "torchvision", "numpy", "pillow")},
                threads=4)


def members(names, person, clip):
    prefix = f"{person}/video/{clip}/"
    frames = sorted((int(s[len(prefix):]), s) for s in names if s.startswith(prefix) and s[len(prefix):].isdigit())
    if len({n for n, _ in frames}) != len(frames):
        raise ValueError("ambiguous source frame numbers")
    return frames


def locate(image, detector):
    """Shipped single-face gate and head_yaw's unitless nose displacement, with one detection."""
    if min(image.size) < detector.min_face_size:
        return "too_small", None, None
    boxes, probabilities, points = detector.detect(image, landmarks=True)
    if boxes is None:
        return "no_face", None, None
    eligible = np.flatnonzero(probabilities >= .95)
    if len(eligible) != 1:
        return "low_confidence" if not len(eligible) else "multiple_faces", None, None
    index = eligible[0]
    left, right, nose = points[index][:3]
    dx, dy = float(right[0] - left[0]), float(right[1] - left[1])
    distance = hypot(dx, dy)
    if not isfinite(atan2(dy, dx)) or not isfinite(distance) or distance < 1:
        return "invalid_landmarks", None, None
    yaw = (float(nose[0]) - (float(left[0]) + float(right[0])) / 2) / distance
    # facenet-pytorch can return arrays of Python floats with dtype=object.
    box = np.asarray(boxes[index], dtype=np.float64)
    if not isfinite(yaw) or box.shape != (4,) or not np.isfinite(box).all():
        return "invalid_landmarks", None, None
    return "ok", yaw, box


def choose(candidates, targets):
    """Each measured view is eligible for at most one scheduled slot."""
    selected = [None] * len(targets)
    for candidate in candidates:
        if candidate["status"] != "ok":
            continue
        distances = np.round(abs(targets - candidate["yaw"]), decimals=12)
        j = int(np.argmin(distances))
        if distances[j] > TOLERANCE:
            continue
        old = selected[j]
        if old is None or distances[j] < round(abs(targets[j] - old["yaw"]), 12):
            selected[j] = candidate
    return selected


def elapsed(start):
    return 1000 * (perf_counter() - start)


@torch.inference_mode()
def measure_clip(archive, frames, targets, detector, identity, used):
    start = perf_counter()
    candidates = []
    positive = negative = confirmed = False
    decode_ms = detect_ms = 0.
    for ordinal in range(0, ceil(.65 * len(frames)), 2):
        number, member = frames[ordinal]
        stamp = perf_counter()
        data = archive.read(member)
        try:
            with Image.open(BytesIO(data)) as source:
                if source.mode != "RGB" or source.size != (512, 384):
                    raise ValueError("unexpected publisher camera format")
                image = source.copy()
        except (OSError, UnidentifiedImageError):
            image = None
        decode_ms += elapsed(stamp)
        stamp = perf_counter()
        status, yaw, box = locate(image, detector) if image is not None else ("decode_failure", None, None)
        loc_ms = elapsed(stamp)
        detect_ms += loc_ms
        candidates.append(dict(ordinal=ordinal, number=number, member=member, status=status, yaw=yaw,
                               box=box.tolist() if box is not None else None, localization_ms=loc_ms))
        if yaw is not None:
            positive |= yaw >= .25
            negative |= yaw <= -.25
            if positive and negative and abs(yaw) <= .075:
                confirmed = True
                break
    available = candidates if confirmed else [r for r in candidates if r["ordinal"] < ceil(.5 * len(frames))]
    selections = choose(available, targets)
    scan_ms = elapsed(start)
    vectors = np.full((len(targets), 512), np.nan, np.float32)
    angles = np.full(len(targets), np.nan)
    slots = []
    for i, row in enumerate(selections):
        if row is None:
            reason = ("missing_recording" if not frames else "no_usable_localization"
                      if not any(r["status"] == "ok" for r in available) else "target_unobserved")
            slots.append(dict(target=float(targets[i]), status=reason))
            continue
        data = archive.read(row["member"])
        checksum = sha256(data).hexdigest()
        if checksum in used:
            slots.append(dict(target=float(targets[i]), status="repeated_bytes", member=row["member"]))
            continue
        used.add(checksum)
        with Image.open(BytesIO(data)) as source:
            image = source.copy()
        stamp = perf_counter()
        crop = extract_face(image, np.asarray(row["box"]), detector.image_size, detector.margin)
        embedding = identity(fixed_image_standardization(crop).unsqueeze(0))[0].numpy()
        encode_ms = elapsed(stamp)
        if embedding.shape != (512,) or not np.isclose(np.linalg.norm(embedding), 1, atol=1e-5, rtol=0):
            raise ValueError("invalid frozen identity embedding")
        vectors[i] = embedding
        angles[i] = row["yaw"]
        slots.append(dict(target=float(targets[i]), status="ok", member=row["member"], ordinal=row["ordinal"],
                          sha256=checksum, yaw=row["yaw"], encode_ms=encode_ms, localization_ms=row["localization_ms"]))
    log = dict(total_frames=len(frames), scanned=len(candidates), eligible_window=len(available),
               confirmed_sweep=confirmed, positive_excursion=positive, negative_excursion=negative,
               scan_ms=scan_ms, decode_ms=decode_ms, detection_ms=detect_ms, total_ms=elapsed(start),
               candidate_reasons=dict(Counter(r["status"] for r in candidates)),
               eligible_reasons=dict(Counter(r["status"] for r in available)), slots=slots, candidates=candidates)
    return vectors, angles, log


def quantiles(values):
    if not values:
        return None
    return dict(zip(("median", "p95"), np.percentile(values, [50, 95]).tolist()))


def coverage(records):
    summary = {}
    for role, visits in (("enrollment", (0,)), ("verification", (1, 2))):
        clips = [r["clips"][v] for r in records for v in visits]
        slots = [slot for c in clips for slot in c["slots"]]
        ok = [s for s in slots if s["status"] == "ok"]
        summary[role] = dict(
            recordings=len(clips), present_recordings=sum(bool(c["total_frames"]) for c in clips),
            confirmed_sweeps=sum(c["confirmed_sweep"] for c in clips),
            fully_sampled_recordings=sum(all(s["status"]=="ok" for s in c["slots"]) for c in clips),
            candidates_scanned=sum(c["scanned"] for c in clips),
            candidate_reasons=dict(sum((Counter(c["candidate_reasons"]) for c in clips), Counter())),
            eligible_candidate_reasons=dict(sum((Counter(c["eligible_reasons"]) for c in clips), Counter())),
            slot_reasons=dict(Counter(s["status"] for s in slots)),
            timing_ms={name:quantiles([c[name] for c in clips]) for name in
                       ("scan_ms","decode_ms","detection_ms","total_ms")},
            selected_encode_ms=quantiles([s["encode_ms"] for s in ok]),
            selected_locate_and_encode_ms=quantiles([s["localization_ms"]+s["encode_ms"] for s in ok]),
            view_targets=[dict(target=slots_j[0]["target"], selected=sum(s["status"]=="ok" for s in slots_j),
                               scheduled=len(slots_j),
                               abs_pose_error=quantiles([abs(s["yaw"]-s["target"]) for s in slots_j if s["status"]=="ok"]))
                          for slots_j in zip(*(c["slots"] for c in clips))])
    enrollment_counts = [sum(s["status"] == "ok" for s in r["clips"][0]["slots"]) for r in records]
    summary["enrollment"]["usable_view_count_histogram"] = dict(Counter(enrollment_counts))
    summary["enrollment"]["at_least_three_views"] = sum(n >= 3 for n in enrollment_counts)
    return summary


def process_person(person, entry, cache, config, detector, identity, wait):
    while wait and not fetch.ready(entry):
        sleep(3)
    dest = cache / person
    if dest.exists():
        manifest = json.loads((dest / "receipt.json").read_text())
        if (manifest["config"] != config or manifest["publisher_archive_md5"] != entry["checksum"]
                or manifest["observations_sha256"] != digest(dest / "views.npz")
                or manifest["records_sha256"] != digest(dest / "record.json")):
            raise ValueError("cached subject evidence differs from its registration")
        return
    with TemporaryDirectory(dir=cache) as tmp:
        work = Path(tmp) / "person"
        work.mkdir(mode=0o700)
        record = dict(person=person, clips=[])
        used = set()
        outputs = []
        with fetch.open_archive(entry) as archive:
            for i, clip in enumerate(CLIPS):
                frames = members(archive.namelist(), person, clip)
                embeddings, yaw, log = measure_clip(archive, frames, GALLERY if i == 0 else PROBES,
                                                     detector, identity, used)
                outputs.append((embeddings, yaw))
                record["clips"].append(log)
        np.savez(work / "views.npz", gallery=outputs[0][0], gallery_yaw=outputs[0][1],
                 probe=np.stack([p[0] for p in outputs[1:]]), probe_yaw=np.stack([p[1] for p in outputs[1:]]))
        save_json(work / "record.json", record)
        save_json(work / "receipt.json", dict(config=config, publisher_archive_md5=entry["checksum"],
                  transport="whole_zip_md5" if (ARCHIVES / entry["key"]).is_file() else "partial_member_crc",
                  observations_sha256=digest(work / "views.npz"), records_sha256=digest(work / "record.json")))
        work.rename(dest)


def run(stage, wait=False, development_lock=None, lock_sha256=None):
    entries = inventory()
    people = sorted(partition(entries)[stage])
    if stage == "evaluation":
        if not development_lock or not lock_sha256 or digest(development_lock) != lock_sha256:
            raise ValueError("evaluation acquisition requires an independently checkpointed development lock")
        lock = json.loads(development_lock.read_text())
        if (lock["stage"] != "development" or lock["observations_sha256"] !=
                digest(PRIVATE / "development/observations.npz")):
            raise ValueError("development lock does not identify the development observations")
        reg = json.loads((PRIVATE / "development/receipt.json").read_text())
        if reg["config"] != configuration():
            raise ValueError("acquisition changed since development")
    dest = PRIVATE / stage
    if dest.exists():
        raise ValueError("completed observations already exist")
    cache = PRIVATE / "acquisition-cache" / stage
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    torch.set_num_threads(4)
    detector, identity = models()
    # Warm crop and inference paths with an existing generated fixture.
    with Image.open(ROOT / "demo/rejected_fake.png") as img, torch.inference_mode():
        image = img.convert("RGB")
        reason, _, box = locate(image, detector)
        if reason != "ok":
            raise ValueError("warmup fixture failed")
        pixels = extract_face(image, box, detector.image_size, detector.margin)
        identity(fixed_image_standardization(pixels).unsqueeze(0))
    config = configuration()
    records = []
    arrays = {k: [] for k in ("gallery", "gallery_yaw", "probe", "probe_yaw")}
    receipts = []
    for i, person in enumerate(people, 1):
        process_person(person, entries[person], cache, config, detector, identity, wait)
        folder = cache / person
        records.append(json.loads((folder / "record.json").read_text()))
        receipts.append(digest(folder / "receipt.json"))
        with np.load(folder / "views.npz", allow_pickle=False) as observations:
            for key in arrays:
                arrays[key].append(observations[key])
        print(f"{stage}: prepared {i}/{len(people)} rotation sets", flush=True)
    # Rejected duplicate bytes within an identity were recorded above. Cross-person
    # exact reuse is a provenance failure and must not silently enter calibration.
    hashes = [s["sha256"] for r in records for c in r["clips"] for s in c["slots"] if s["status"]=="ok"]
    if len(set(hashes)) != len(hashes):
        raise ValueError("selected media reused between subjects")
    if stage == "evaluation":
        dev_hashes = PRIVATE / "development/selected-digests.json"
        if digest(dev_hashes) != reg["selected_digests_sha256"]:
            raise ValueError("development frame lineage changed")
        dev_rows = json.loads(dev_hashes.read_text())
        if set(hashes).intersection(dev_rows):
            raise ValueError("selected media reused between panels")
    summary = coverage(records)
    bracketing = Counter()
    for galleries, probes in zip(arrays["gallery_yaw"], arrays["probe_yaw"]):
        if np.isfinite(galleries).all():
            for yaw in probes.ravel():
                if np.isfinite(yaw):
                    bracketing["scored_owner_probes"] += 1
                    bracketing["own_range_contains_probe"] += int(galleries.min() <= yaw <= galleries.max())
    summary["measured_owner_bracketing"] = dict(bracketing)
    with TemporaryDirectory(dir=PRIVATE) as tmp:
        work = Path(tmp) / "split"
        work.mkdir(mode=0o700)
        np.savez(work / "observations.npz", people=people, **{k:np.stack(v) for k,v in arrays.items()},
                 gallery_targets=GALLERY, targets=PROBES, familiar=np.isin(PROBES, GALLERY))
        save_json(work / "selected-digests.json", hashes)
        save_json(work / "coverage.json", summary)
        save_json(work / "receipt.json", dict(stage=stage, config=config, person_receipt_digests=receipts,
                  coverage_sha256=digest(work / "coverage.json"), observations_sha256=digest(work / "observations.npz"),
                  selected_digests_sha256=digest(work / "selected-digests.json"), development_lock_sha256=lock_sha256))
        work.rename(dest)
    print(f"{stage}: private observations closed, SHA-256 {digest(dest / 'observations.npz')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "evaluation"))
    parser.add_argument("--wait", action="store_true", help="wait for serial source archive delivery")
    parser.add_argument("--development-lock", type=Path)
    parser.add_argument("--lock-sha256")
    args = parser.parse_args()
    os.umask(0o077)
    run(args.stage, args.wait, args.development_lock, args.lock_sha256)
