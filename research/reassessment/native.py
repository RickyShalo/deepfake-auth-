"""Feasibility diagnostics on approved parent pairs and their captures. Keep output private."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from research.milestone.corruptions import apply
from research.readout import external
from research.readout.pixels import LOCAL, CONDITIONS, checked, sources
from research.readout.study import primary
from .forensic import close, order

ARMS = ("scalar", "nonlinear", "token")
DIM = (None, "dim_capture/3")


def schedule_and_plan(plan, excluded):
    cells = external.validate(plan, excluded)
    if plan.get("authorized_native_order") != ["real", "synthetic"]:
        raise ValueError("require documented parent authorization and role order")
    if plan.get("authorized_dim_control") is not True:
        raise ValueError("require approved digital parent intervention")
    minimum = plan.get("minimum_unique_pairs")
    if type(minimum) is not int or minimum < 1:
        raise ValueError("freeze positive one-use support minimum in manifest")
    expanded = []
    for pair in plan["pairs"]:
        real, fake = pair["parents"]
        native = dict(real=real, synthetic=fake)
        expanded.append(dict(pair, captures=[native, *pair["captures"]]))
    return [(None, None), *cells, DIM], dict(plan, pairs=expanded)


def dim_control(data):
    """Use the 4F operator and source seed, with lossless in-memory transport."""
    with Image.open(BytesIO(data)) as frame:
        image = apply(frame.convert("RGB"), sha256(data).hexdigest(), "dim_capture", 3)
    buf = BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def extract(plan, schedule, directory, measure):
    # The first pass also enforces the original size limit before rendering.
    x = external.extract(plan, schedule[:-1], directory, measure)
    native = [dict(captures=p["captures"][:1]) for p in plan["pairs"]]
    dim = external.extract(dict(pairs=native), [DIM], directory, lambda b: measure(dim_control(b)))
    return np.concatenate((x, dim), axis=1)


def diagnostic(scores, width, minimum):
    """Rows are complete matched groups. Columns are real then synthetic."""
    n = len(scores["scalar"])
    result = dict(groups=n, status="unsupported")
    if not n:
        return result
    y = np.tile([0, 1], n)
    columns = {k: v.reshape(-1, 1) for k, v in scores.items()}
    result["within_parent"] = {}
    result["auc"] = {}
    for k, s in scores.items():
        delta = s[:, 1]-s[:, 0]
        result["within_parent"][k] = float(((delta > 0)+.5*(delta == 0)).mean())
        result["auc"][k] = float(order(columns[k], y)[0])
    r, f = scores["scalar"].T
    if not np.any(abs(f[:, None]-r) <= width):
        result["one_use_count"] = 0
        return result
    single = close(columns, y, 0, width, once=True)
    result["one_use_count"] = single["pairs"]
    if single["pairs"] < minimum:
        return result
    result.update(status="descriptive", all_close=close(columns, y, 0, width), one_use=single)
    return result


def evaluate(plan, schedule, x, train, calibration):
    valid = np.isfinite(x).all(axis=-1)
    if not valid[:, [0, -1]].all():
        raise ValueError("native and digital control measurements required")
    cells = external.evaluate(plan, schedule, x, train, calibration)
    scores = {k: np.full(valid.shape, np.nan) for k in ARMS}
    for k, values, _, _ in primary(train, calibration, x[valid][:, None, :]):
        if k in scores:
            scores[k][valid] = values.ravel()
    width = .01*train[0][..., 0].std()
    families = np.array([p["family"] for p in plan["pairs"]])
    for row in cells:
        j = schedule.index((row["device"], row["pipeline"]))
        paired = (families == row["family"]) & valid[:, j].all(axis=1)
        columns = {"observed": j}
        if j:
            columns["native_same_groups"] = 0
        if row["device"] is not None:
            columns["dim_same_groups"] = -1
        for k, col in columns.items():
            row[k] = diagnostic({a: v[paired, col] for a, v in scores.items()},
                                width, plan["minimum_unique_pairs"])
    return dict(close_width=width, minimum_unique_pairs=plan["minimum_unique_pairs"], cells=cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    raw = args.manifest.read_bytes()
    if sha256(raw).hexdigest() != args.sha256:
        raise ValueError("manifest changed")
    schedule, plan = schedule_and_plan(json.loads(raw), external.inventory())
    groups, metadata = sources()
    dev = []
    for split in ("fit", "calibration"):
        keys = groups[split]
        y = np.array([int(metadata[h]["label"]) for h in keys])
        dev.append((checked(split, keys, y, LOCAL/f"{split}.npz", CONDITIONS[:3], 1160), y))
    from detector_runtime import community_model
    torch.set_num_threads(3)
    processor, model, device = community_model()
    if device != "cpu":
        raise ValueError("use CPU only")
    x = extract(plan, schedule, args.manifest.resolve().parent,
                lambda data: external.measure(data, processor, model))
    print(json.dumps(dict(manifest=args.sha256, **evaluate(plan, schedule, x, *dev)),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
