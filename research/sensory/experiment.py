"""Fit the sensory experiment on development sources, then score its locked holdout."""
import argparse
import csv
import hashlib
import io
import json
import math
import platform
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
import torch

from research.sensory.contrast import contrast_view
from research.sensory.sources import ROOT, select_sources, read_csv

sys.path.insert(0, str(ROOT))
from detector_runtime import community_model, THRESHOLD

ARCHIVE = ROOT / ".runtime/development/official.zip"
CONDITIONS = ("clean", "jpeg80", "resize128", "dim")
FIELDS = ("sha256", "split", "label", "condition", "original", "contrast",
          "original_ms", "contrast_ms")
DIM_LUT = [round(255 * (i / 255) ** 1.6) for i in range(256)] * 3


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def put_csv(path, fields, rows):
    with NamedTemporaryFile(mode="w", dir=path.parent, newline="", delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    Path(stream.name).replace(path)


def renditions(original):
    yield "clean", original
    with io.BytesIO() as buffer:
        original.save(buffer, "JPEG", quality=80, subsampling=2)
        buffer.seek(0)
        with Image.open(buffer) as jpeg:
            yield "jpeg80", jpeg.convert("RGB")
    yield "resize128", original.resize((128, 128), Image.Resampling.BICUBIC).resize(
        original.size, Image.Resampling.BICUBIC)
    yield "dim", original.point(DIM_LUT)


def score_sources(panel):
    torch.set_num_threads(4)
    processor, model, device = community_model()
    if device != "cpu":
        raise ValueError("This timing protocol requires DFA_DEVICE=cpu.")

    def score(image):
        pixels = processor(images=image, return_tensors="pt").pixel_values
        logit = model(pixel_values=pixels).logits.item()
        if not math.isfinite(logit):
            raise ValueError("Non-finite detector score.")
        return logit

    with ZipFile(ARCHIVE) as archive, torch.inference_mode():
        for _ in range(4):
            score(Image.new("RGB", (256, 256), "gray"))
        for index, source in enumerate(panel):
            data = archive.read(source["path"])
            if hashlib.sha256(data).hexdigest() != source["sha256"]:
                raise ValueError("Source digest differs from the audited inventory.")
            with Image.open(io.BytesIO(data)) as image:
                original = image.convert("RGB")
            for condition, observation in renditions(original):
                start = perf_counter_ns()
                raw = score(observation)
                middle = perf_counter_ns()
                adapted = score(contrast_view(observation))
                end = perf_counter_ns()
                yield dict(sha256=source["sha256"], split=source["split"], label=source["label"],
                           condition=condition, original=raw, contrast=adapted,
                           original_ms=(middle-start)/1e6, contrast_ms=(end-middle)/1e6)
            if (index + 1) % 64 == 0:
                print(f"Scored {index + 1}/{len(panel)} sources", flush=True)


def fit_rule(rows, columns):
    fit = [row for row in rows if row["split"] == "fit"]
    real = [row for row in rows if row["split"] == "calibration" and row["label"] == "0"]
    x = np.array([[float(row[key]) for key in columns] for row in fit])
    mean, scale = x.mean(axis=0), x.std(axis=0)
    estimator = LogisticRegression(C=1, max_iter=1000, tol=1e-9)
    estimator.fit((x - mean) / scale, [int(r["label"]) for r in fit])
    # Fold the fitted standardization into the affine log-odds.
    weights = estimator.coef_[0] / scale
    intercept = float(estimator.intercept_[0] - weights @ mean)
    rule = dict(columns=columns, weights=weights.tolist(), intercept=intercept)
    scores = sorted((linear_score(rule, r) for r in real), reverse=True)
    rule["threshold"] = math.nextafter(scores[len(scores) // 100], math.inf)
    rule["calibration_real_flagged"] = sum(s >= rule["threshold"] for s in scores)
    rule["calibration_real_total"] = len(scores)
    return rule


def linear_score(rule, row):
    return rule["intercept"] + sum(w * float(row[key]) for key, w in zip(rule["columns"], rule["weights"]))


def inputs():
    here = Path(__file__).resolve().parent
    files = [here / name for name in ("experiment.py", "sources.py", "contrast.py")]
    files += [ROOT / "detector_runtime.py", ROOT / "results/development/locked.json",
              ROOT / "results/development/inventory.csv", ROOT / "results/development/external-inventory.csv"]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / name for name in ("sources.csv", "development.csv", "lock.json")]
    if any(p.exists() for p in paths):
        raise FileExistsError("Use a new directory for an independent fit.")
    panel = select_sources()
    manifest, development, lock = paths
    put_csv(manifest, panel[0].keys(), panel)
    put_csv(development, FIELDS, score_sources([r for r in panel if r["split"] != "evaluation"]))
    rows = read_csv(development)
    rules = {"baseline": {"columns": ["original"], "weights": [1.0], "intercept": 0.0,
                          "threshold": THRESHOLD},
             "recalibrated": fit_rule(rows, ["original"]),
             "two_view": fit_rule(rows, ["original", "contrast"])}
    record = dict(rules=rules, source_manifest_sha256=digest(manifest),
                  development_sha256=digest(development), inputs=inputs(), conditions=CONDITIONS,
                  python=platform.python_version(), system=platform.platform(),
                  architecture=platform.machine(), torch=torch.__version__, threads=4)
    lock.write_text(json.dumps(record, indent=2) + "\n")


def evaluate(directory):
    lock = json.loads((directory / "lock.json").read_text())
    manifest = directory / "sources.csv"
    if (digest(manifest) != lock["source_manifest_sha256"] or inputs() != lock["inputs"]
            or digest(directory / "development.csv") != lock["development_sha256"]):
        raise ValueError("Experiment inputs differ from the development lock.")
    output = directory / "evaluation.csv"
    if output.exists():
        raise FileExistsError("This directory already contains evaluation scores.")
    panel = [r for r in read_csv(manifest) if r["split"] == "evaluation"]
    put_csv(output, FIELDS, score_sources(panel))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    (prepare if args.stage == "fit" else evaluate)(args.directory)
