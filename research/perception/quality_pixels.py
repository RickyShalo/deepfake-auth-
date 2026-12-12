"""Reconstruct authorized development frames, cache only local frame-level measurements."""
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import resource
from time import perf_counter_ns
import tracemalloc
from zipfile import ZipFile

import numpy as np
from PIL import Image

from research.milestone.corruptions import LEVELS, apply, jpeg, resample

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".runtime/phase4/quality"
SENSORY = ROOT / "results/sensory"
FAMILIAR = ("clean", "jpeg80", "resize128")
PROBE = FAMILIAR + ("dim", "jpeg60", "dim_capture/3")
PANEL = ("clean",) + tuple(f"{name}/{level}" for name in LEVELS for level in (1, 2, 3))
FEATURES = ("mean", "contrast", "clipping", "adjacent", "second", "diagonal", "grid")
GAMMA = [round(255 * (i / 255) ** 1.6) for i in range(256)] * 3


def quality(image):
    """Single RGB frame only. Absolute differences are in 8-bit grayscale units."""
    y = np.asarray(image.convert("L"), dtype=np.float32)
    if min(y.shape) <= 8:
        raise ValueError("insufficient pixels for grid contrast")
    dx, dy = np.diff(y, axis=1), np.diff(y, axis=0)
    d1 = (np.abs(dx).mean() + np.abs(dy).mean()) / 2
    d2 = (np.abs(np.diff(dx, axis=1)).mean() + np.abs(np.diff(dy, axis=0)).mean()) / 2
    diagonal = np.abs(np.diff(dx, axis=0)).mean() / 2
    boundary_sum = np.abs(dx[:, 7::8]).sum() + np.abs(dy[7::8]).sum()
    n = dx[:, 7::8].size + dy[7::8].size
    interior = (np.abs(dx).sum() + np.abs(dy).sum() - boundary_sum) / (dx.size + dy.size - n)
    return np.array([y.mean(), y.std(), ((y <= 2) | (y >= 253)).mean(), np.log1p(d1),
                     np.log1p(d2), np.log1p(diagonal), np.log((1 + boundary_sum / n) / (1 + interior))])


def render(image, digest, name):
    if name == "clean":
        return image
    if name == "jpeg80":
        return jpeg(image, 80)
    if name == "resize128":
        return resample(image, .5)
    if name == "dim":
        return image.point(GAMMA)
    if name == "jpeg60":
        return apply(image, digest, "jpeg", 3)
    family, level = name.split("/")
    return apply(image, digest, family, int(level))


def rows(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def select():
    lock = json.loads((SENSORY / "lock.json").read_text())
    hashes = {SENSORY / "sources.csv": lock["source_manifest_sha256"],
              SENSORY / "development.csv": lock["development_sha256"]}
    for filename in ("inventory.csv", "external-inventory.csv"):
        name = "results/development/" + filename
        hashes[ROOT / name] = lock["inputs"][name]
    for path, expected in hashes.items():
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"development input digest mismatch: {path.name}")
    excluded = {r["sha256"] for r in rows(SENSORY / "sources.csv")}
    scores = {"fit": {}, "calibration": {}, "historical": {}}
    for row in rows(SENSORY / "development.csv"):
        if row["condition"] in FAMILIAR:
            cells = scores[row["split"]].setdefault(row["sha256"], {})
            cells[row["condition"]] = (int(row["label"]), float(row["original"]))
    for row in rows(ROOT / "results/robustness/paired.csv"):
        if row["panel"] != "comparison":
            continue
        cells = scores["historical"].setdefault(row["source_sha256"], {})
        key = "clean" if row["family"] == "clean" else row["family"] + "/" + row["severity"]
        if key in cells:
            raise ValueError("duplicate source and condition")
        cells[key] = (int(row["label"]), float(row["community_logit"]))

    # Read only historical duplicate metadata. Load pixels strictly by eligible role below.
    inventory = ROOT / "results/development/inventory.csv"
    group_sizes = Counter(r["group"] for r in rows(inventory))
    eligible = {r["sha256"]: r for r in rows(inventory)
                if r["role"] == "comparison" or (r["role"] == r["split"] == "train"
                                                and group_sizes[r["group"]] == 1)}
    external = list(rows(ROOT / "results/development/external-inventory.csv"))
    excluded.update(r["sha256"] for r in external)
    phashes = [int(r["phash"], 16) for r in external]
    fresh = []
    for label in ("0", "1"):
        candidates = [h for h, r in eligible.items()
                      if h not in excluded and r["role"] == "train" and r["label"] == label]
        selected = 0
        for h in sorted(candidates, key=lambda h: sha256(("phase4d/1/" + h).encode()).digest()):
            fingerprint = int(eligible[h]["phash"], 16)
            if any((fingerprint ^ p).bit_count() <= 4 for p in phashes):
                continue
            fresh.append(h)
            selected += 1
            if selected == 128:
                break
    sources = {key: sorted(part) for key, part in scores.items()}
    sources["fresh"] = sorted(fresh)
    groups = set()
    for key, count in (("fit", 384), ("calibration", 512), ("historical", 128), ("fresh", 256)):
        names = sources[key]
        if len(names) != count or sum(int(eligible[h]["label"]) for h in names) != count // 2:
            raise ValueError("incomplete or unbalanced partitions")
        for h in names:
            item = eligible[h]
            if item["group"] in groups or item["role"] != ("comparison" if key == "historical" else "train"):
                raise ValueError("nonindependent group or unauthorized role")
            groups.add(item["group"])
    return sources, eligible, scores


def times(values):
    return dict(zip(("p50_ms", "p95_ms"), np.percentile(values, [50, 95]).tolist()))


def extract():
    import torch
    from detector_runtime import community_model
    torch.set_num_threads(3)
    processor, model, device = community_model()
    if device != "cpu":
        raise ValueError("use default CPU for consistent inference")

    @torch.inference_mode()
    def predict(images):
        inputs = processor(images=images, return_tensors="pt")
        return model(pixel_values=inputs.pixel_values).logits[:, 0].numpy()

    sources, eligible, scores = select()
    arrays, receipts = {}, {}
    CACHE.mkdir(parents=True, exist_ok=True)
    with ZipFile(ROOT / ".runtime/development/official.zip") as archive:
        for key, conditions in (("fresh", PROBE), ("fit", FAMILIAR), ("calibration", FAMILIAR),
                                ("historical", PANEL)):
            values, labels, diagnostics, batches = [], [], [], []
            for index, h in enumerate(sources[key]):
                item = eligible[h]
                data = archive.read(item["path"])
                if sha256(data).hexdigest() != h:
                    raise ValueError("archive hash mismatch")
                with Image.open(BytesIO(data)) as decoded:
                    image = decoded.convert("RGB")
                if image.size != (256, 256):
                    raise ValueError("unexpected source size")
                frames = [render(image, h, name) for name in conditions]
                label = int(item["label"])
                labels.append(label)
                if key == "fresh":
                    start = perf_counter_ns()
                    logits = predict(frames)
                    batches.append((perf_counter_ns() - start) / 1e6)
                else:
                    stored = scores[key][h]
                    if set(stored) != set(conditions) or any(v[0] != label for v in stored.values()):
                        raise ValueError("schedule or label mismatch")
                    logits = [stored[c][1] for c in conditions]
                q = []
                for frame in frames:
                    start = perf_counter_ns()
                    q.append(quality(frame))
                    diagnostics.append((perf_counter_ns() - start) / 1e6)
                values.append(np.column_stack((logits, q)))
                if (index + 1) % 128 == 0:
                    print(key, index + 1, flush=True)
            if not np.isfinite(values).all():
                raise ValueError("nonfinite measurement")
            arrays[key] = np.asarray(values)
            arrays[key + "_label"] = np.asarray(labels)
            receipts[key] = dict(sources=len(labels), schedule=list(conditions), quality=times(diagnostics),
                                 panel_digest=sha256("".join(sources[key]).encode()).hexdigest())
            if batches:
                receipts[key]["cpu_batch_6"] = times(batches)
    tracemalloc.start()
    quality(image)
    receipts["quality_peak_python_bytes"] = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    receipts["extraction_peak_rss_macos_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    np.savez(CACHE / "measurements.npz", **arrays, receipts=json.dumps(receipts))


if __name__ == "__main__":
    extract()
