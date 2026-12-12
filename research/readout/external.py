"""Offline matched-origin transfer audit, for a separately authorized, locked panel only."""
import argparse
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch

from research.perception.features import ROOT, records
from research.perception.quality_pixels import quality
from .pixels import LOCAL, checked, CONDITIONS, sources
from .study import accuracy, primary


def inventory():
    return {r["sha256"] for name in ("inventory", "external-inventory")
            for r in records(f"results/development/{name}.csv")}


def validate(plan, excluded):
    """Plan completeness is independent of the number of successful captures."""
    if plan.get("authorized") is not True or plan.get("role") != "external_assessment":
        raise ValueError("explicit approval and external assessment role required")
    families, devices, pipelines = (plan[k] for k in ("families", "devices", "pipelines"))
    for labels in (families, devices, pipelines):
        if (not isinstance(labels, list) or len(set(labels)) != len(labels) or len(labels) < 2
                or any(not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", s) for s in labels)):
            raise ValueError("declare at least two distinct groups for every factor")
    seen, groups, schedule = set(excluded), set(), list(product(devices, pipelines))

    def unique(h):
        if not isinstance(h, str) or not re.fullmatch("[a-f0-9]{64}", h) or h in seen:
            raise ValueError("overlapping or malformed digest")
        seen.add(h)

    for pair in plan["pairs"]:
        if (pair["family"] not in families or not pair["group"] or pair["group"] in groups
                or len(pair["parents"]) != 2):
            raise ValueError("missing or reused source group")
        groups.add(pair["group"])
        for parent in pair["parents"]:
            unique(parent)
        captures = pair["captures"]
        if [(c["device"], c["pipeline"]) for c in captures] != schedule:
            raise ValueError("incomplete or reordered capture schedule")
        for c in captures:
            for key in ("real", "synthetic"):
                if c[key] is not None:
                    unique(c[key])
    for family in families:
        if sum(p["family"] == family for p in plan["pairs"]) < 2:
            raise ValueError("at least two independent pairs per family required")
    return schedule


@torch.inference_mode()
def measure(data, processor, model):
    with Image.open(BytesIO(data)) as frame:
        if frame.width*frame.height > 24_000_000 or min(frame.size) <= 8:
            raise ValueError("outside the image size contract")
        image = frame.convert("RGB")
    x = processor(images=image, return_tensors="pt").pixel_values
    z = model.vit(pixel_values=x).last_hidden_state[:, 0]
    return np.r_[model.classifier(z).item(), quality(image), z[0].numpy()]


def extract(plan, schedule, directory, measure_one):
    # The predictor receives only bytes. The plan's annotations are for accounting.
    x = np.full((len(plan["pairs"]), len(schedule), 2, 392), np.nan)
    for i, pair in enumerate(plan["pairs"]):
        for j, capture in enumerate(pair["captures"]):
            for k, key in enumerate(("real", "synthetic")):
                digest = capture[key]
                if digest is None:
                    continue
                path = directory / digest
                if path.is_symlink() or not path.is_file():
                    raise ValueError("declared input missing or not a local file")
                raw = path.read_bytes()
                if sha256(raw).hexdigest() != digest:
                    raise ValueError("external input digest mismatch")
                x[i, j, k] = measure_one(raw)
                if not np.isfinite(x[i, j, k]).all():
                    raise ValueError("nonfinite external measurement")
    return x


def evaluate(plan, schedule, x, train, calibration):
    """Absolute counts use every available exposure. Paired contrasts use complete pairs."""
    cells = []
    family = np.array([p["family"] for p in plan["pairs"]])
    for name, (j, (device, pipeline)) in product(plan["families"], enumerate(schedule)):
        pairs = x[family == name, j]
        valid = np.isfinite(pairs).all(axis=-1)
        cell = dict(family=name, device=device, pipeline=pipeline, scheduled_per_class=len(pairs),
                    available_real_synthetic=valid.sum(axis=0).tolist(),
                    unresolved_real_synthetic=(~valid).sum(axis=0).tolist(),
                    complete_pairs=int(valid.all(axis=1).sum()))
        cells.append(cell)
        if not valid.any():
            continue
        ix, y = np.where(valid)
        scores = list(primary(train, calibration, pairs[valid][:, None, :]))
        control = scores[0][1] >= scores[0][2]
        cell["methods"] = {}
        for arm, s, boundary, odds in scores:
            cell["methods"][arm] = dict(real_flags=int((s[y == 0] >= boundary).sum()),
                                        synthetic_misses=int((s[y == 1] < boundary).sum()))
            paired = valid.all(axis=1)[ix]
            if not paired.any():
                continue
            cell["methods"][arm]["paired"] = accuracy(s[paired], y[paired], odds[paired],
                                                      boundary, control[paired])
        if cell["complete_pairs"] >= 2:
            flags = {a: s[paired].reshape(-1, 2) >= b for a, s, b, _ in scores}
            delta = flags["token"].astype(int) - flags["scalar"]
            delta[:, 1] *= -1
            rng = np.random.default_rng(40562)
            draws = [d.mean(axis=0) for d in (delta[rng.integers(len(delta), size=len(delta))]
                                              for _ in range(2000))]
            cell["token_minus_scalar_fpr_miss"] = dict(point=delta.mean(axis=0).tolist(),
                fixed_model_ci95_low_high=np.percentile(draws, [2.5, 97.5], axis=0).tolist())
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--sha256", required=True, help="independently frozen manifest digest")
    args = parser.parse_args()
    raw = args.manifest.read_bytes()
    if sha256(raw).hexdigest() != args.sha256:
        raise ValueError("manifest changed")
    plan = json.loads(raw)
    schedule = validate(plan, inventory())
    names, metadata = sources()
    dev = []
    for split in ("fit", "calibration"):
        y = np.array([int(metadata[h]["label"]) for h in names[split]])
        dev.append((checked(split, names[split], y, LOCAL/f"{split}.npz", CONDITIONS[:3], 1160), y))
    from detector_runtime import community_model
    torch.set_num_threads(3)
    processor, model, device = community_model()
    if device != "cpu":
        raise ValueError("use CPU only")
    x = extract(plan, schedule, args.manifest.resolve().parent, lambda b: measure(b, processor, model))
    print(json.dumps(dict(manifest=args.sha256, cells=evaluate(plan, schedule, x, *dev)),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
