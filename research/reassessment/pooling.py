"""Three controls for the two-exposure result. No operational use."""
from hashlib import sha256
from io import BytesIO
import json
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch

from research.milestone.corruptions import apply, as_rgb, SEED
from research.perception.quality import cutoff
from research.perception.representations import fit
from research.readout.pixels import digest, load, original_bytes, ROOT, TOKEN
from .forensic_pixels import CACHE, OUT, roster, CAL, SCHEDULE
from .forensic import order

NAMES = ("first", "aligned", "lower", "spatial", "shift")


def spatial(a):
    a = np.asarray(a, dtype=float)
    r = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="reflect")
    center = (1+np.sqrt(6))/5
    adjacent = r[:-2, 1:-1]+r[2:, 1:-1]+r[1:-1, :-2]+r[1:-1, 2:]
    return as_rgb(center*a + (1-center)/4*adjacent)


def controls(im, h):
    a = np.array(apply(im, h, "dim_capture", 3), dtype=float)
    b = np.array(apply(im, "repeat/"+h, "dim_capture", 3), dtype=float)
    reference = np.asarray(ImageEnhance.Brightness(im).enhance(.6).filter(ImageFilter.GaussianBlur(1.6)))
    seed = int.from_bytes(sha256(f"{SEED}/{h}/dim_capture".encode()).digest()[:8], "big")
    noise = np.random.default_rng(seed).normal(0, 12, a.shape)
    np.testing.assert_array_equal(a, np.asarray(as_rgb(reference+noise)))
    start = perf_counter()
    aligned = as_rgb((a+b)/2)
    middle = perf_counter()
    smoothed = spatial(a)
    end = perf_counter()
    lower = as_rgb(reference+noise/np.sqrt(2))
    shifted = as_rgb((a+b[:, np.maximum(0, np.arange(b.shape[1])-1)])/2)
    mse = [np.square(np.asarray(x, dtype=float)-reference).mean()
           for x in (a, aligned, lower, smoothed, shifted)]
    return (lower, smoothed, shifted), mse, (middle-start, end-middle)


@torch.inference_mode()
def extract():
    from detector_runtime import community_model
    torch.set_num_threads(3)
    processor, model, device = community_model()
    if device != "cpu":
        raise ValueError("need CPU")
    groups, inv = roster()
    with ZipFile(ROOT / ".runtime/development/official.zip") as archive:
        for split, names in groups.items():
            arrays, errors, times = [], [], []
            for start in range(0, len(names), 8):
                frames = []
                for h in names[start:start+8]:
                    with Image.open(BytesIO(original_bytes(archive, inv[h]))) as im:
                        new, mse, elapsed = controls(im.convert("RGB"), h)
                    frames.append(new)
                    errors.append(mse)
                    times.append(elapsed)
                block = []
                for xs in zip(*frames, strict=True):
                    x = processor(images=list(xs), return_tensors="pt").pixel_values
                    token = model.vit(pixel_values=x).last_hidden_state[:, 0]
                    block.append(torch.cat((model.classifier(token), token), dim=1).numpy())
                arrays.append(np.stack(block, axis=1))
                if start % 128 == 0:
                    print(split, start+8, flush=True)
            np.savez(CACHE/f"pool_{split}.npz", x=np.concatenate(arrays), schedule=NAMES[2:],
                     y=[int(inv[h]["label"]) for h in names], digest=digest(names), mse=errors,
                     times_ms=1000*np.array(times))


def assess(c, cy, s, y):
    limits = np.array([cutoff(v) for v in c[cy == 0].T])
    tpr = (s[y == 1] >= limits).mean(0)
    fpr = (s[y == 0] >= limits).mean(0)
    metrics = np.stack([order(s, y), tpr, fpr], axis=1)
    return limits, metrics


def bootstrap_index(rng, y):
    return np.concatenate([rng.choice(i, len(i)) for i in (np.flatnonzero(y == 0), np.flatnonzero(y == 1))])


def report():
    (x, y) = load()[0][0]
    w, b = fit(x[..., TOKEN].reshape(-1, 384), np.repeat(y, 3))
    groups, inv = roster()
    measurements = []
    for split, names in groups.items():
        with (np.load(CACHE/f"pool_{split}.npz") as d,
              np.load(CACHE/f"forensic_{split}.npz") as old):
            for data in (d, old):
                np.testing.assert_array_equal(data["y"], [int(inv[h]["label"]) for h in names])
                if str(data["digest"]) != digest(names):
                    raise ValueError("mismatched rosters")
            schedule = CAL if split == "calibration" else SCHEDULE
            if d["schedule"].tolist() != list(NAMES[2:]) or old["schedule"].tolist() != list(schedule):
                raise ValueError("incorrect schedule")
            ix = [schedule.index(k) for k in ("dim", "pixels")]
            combined = np.concatenate([np.concatenate([old["scalar"][:, ix], old["token"][:, ix]], axis=2),
                                       d["x"]], axis=1).astype(float)
            if not np.isfinite(combined).all() or combined.shape != (512, 5, 385):
                raise ValueError("incomplete control grid")
            measurements.append((dict(scalar=combined[..., 0], token=combined[..., 1:] @ w+b), d["y"]))
            if split == "fresh":
                mse = d["mse"].mean(0)
                timing = np.median(d["times_ms"], axis=0)
    (cal, cy), (test, y) = measurements
    result = dict(names=NAMES, mse=mse.tolist(), median_math_ms_aligned_spatial=timing.tolist(),
                  columns=["auc", "tpr", "fpr"], conditional_draws=1000)
    for k in ("scalar", "token"):
        rng = np.random.default_rng(59174)
        bound, point = assess(cal[k], cy, test[k], y)
        draws = []
        for _ in range(1000):
            i, j = bootstrap_index(rng, cy), bootstrap_index(rng, y)
            draws.append(assess(cal[k][i], cy[i], test[k][j], y[j])[1])
        grid = np.array(draws)
        comparisons = {}
        for i in range(2, 5):
            for j in (0, 1):
                comparisons[NAMES[i]+"_minus_"+NAMES[j]] = dict(
                    point=(point[i]-point[j]).tolist(),
                    ci95=np.percentile(grid[:, i]-grid[:, j], [2.5, 97.5], axis=0).T.tolist())
        result[k] = dict(thresholds=bound.tolist(), measures=point.tolist(), contrasts=comparisons)
    (OUT/"pooling.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--extract"]:
        extract()
    elif sys.argv[1:]:
        raise SystemExit("Use --extract to measure controls or no arguments to score")
    else:
        report()
