"""Single-reference camera-A physical-light diagnostic (distinct from the cross-visit protocol)."""
import argparse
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
from research.perceptual.encoder import cosine, encode
from research.perceptual.metrics import _cutoff, _distribution, _ranking, _rates

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / ".runtime/perceptual/muct"
ARCHIVE = PILOT / "muct-a-jpg-v1.tar.gz"
ARCHIVE_SHA = "17567acbf244c6b3cb15382c268a1c581593b1a8b3f3a38fde08be1f2dac0414"
PROTOCOL = ROOT / "docs/PERCEPTUAL_REVIEW_PILOT_PROTOCOL.md"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs():
    files = [PROTOCOL, Path(__file__), ROOT / "research/perceptual/encoder.py",
             ROOT / "research/perceptual/metrics.py", ROOT / "research/sensory/contrast.py",
             ROOT / "results/validation/weights.json"]
    return {p.name: digest(p) for p in files} | {"archive": ARCHIVE_SHA}


def score(people):
    observations = {}
    reasons = {light: Counter() for light in "tuv"}
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for member in archive:
            match = re.fullmatch(r"jpg/i(\d{3})([tuv])a-[fm][gn]\.jpg", member.name)
            if not match or match[1] not in people:
                continue
            key = match.groups()
            if key in observations or not member.isfile():
                raise ValueError("unexpected MUCT archive member")
            with Image.open(BytesIO(archive.extractfile(member).read())) as image:
                if image.mode != "RGB" or sorted(image.size) != [480, 640]:
                    raise ValueError("unexpected camera-A image format")
                result = encode(image, reverse=bool(len(observations) % 2))
            observations[key] = result
            reasons[match[2]][result.reason] += 1
    if len(observations) != len(people) * 3:
        raise ValueError("incomplete capture schedule")
    scores = np.full((2, 2, len(people), len(people)), np.nan)
    for i, owner in enumerate(people):
        for j, other in enumerate(people):
            gallery = observations[other, "t"]
            for h, light in enumerate("uv"):
                probe = observations[owner, light]
                if gallery.reason == probe.reason == "ok":
                    scores[0, h, i, j] = cosine(gallery.a, probe.a)
                    scores[1, h, i, j] = cosine(gallery.b, probe.b)
    return scores, reasons


def summarize(scores, cuts):
    n = scores.shape[-1]
    eye = np.eye(n, dtype=bool)
    genuine = np.broadcast_to(eye, scores.shape[1:])
    out = {}
    for label, group in (("pooled", slice(None)), ("u", slice(0, 1)), ("v", slice(1, 2))):
        subset = scores[:, group]
        is_owner = genuine[group].ravel()
        obs = subset.reshape(2, -1)
        weights = np.ones(is_owner.shape)
        data = {}
        for arm, values in zip(("A", "B"), obs):
            ok = np.isfinite(values)
            arm_stats = _ranking(values[ok], is_owner[ok], weights[ok])
            for name, mask in (("genuine", is_owner), ("impostor", ~is_owner)):
                arm_stats[name] = _distribution(values[ok & mask], weights[ok & mask])
            data[arm] = arm_stats
        paired = np.isfinite(obs).all(axis=0)
        change = obs[1] - obs[0]
        data["paired_score_shift"] = {
            name: _distribution(change[mask & paired], weights[mask & paired])
            for name, mask in (("genuine", is_owner), ("impostor", ~is_owner))}
        for rule, thresholds in (("fixed", [.6, .6]), ("calibrated", cuts)):
            accepted = obs >= np.array(thresholds)[:, None]
            correct = accepted == is_owner
            data[rule] = {}
            for arm, values, cut in zip(("A", "B"), obs, thresholds):
                data[rule][arm] = _rates(values, cut, weights, is_owner)
            data[rule]["paired"] = {
                name: {"repairs": int((~correct[0] & correct[1] & mask).sum()),
                       "regressions": int((correct[0] & ~correct[1] & mask).sum())}
                for name, mask in (("genuine", is_owner), ("impostor", ~is_owner))}
        diagonal = np.diagonal(subset, axis1=2, axis2=3)
        neg = np.where(eye | ~np.isfinite(subset), -np.inf, subset)
        margin = diagonal - np.max(neg, axis=3)
        supported = np.isfinite(margin).all(axis=0)
        data["closest_other_margin"] = dict(count=int(supported.sum()),
            means=[float(m[supported].mean()) for m in margin] if supported.any() else None,
            smaller_in_B=int((supported & (margin[1] < margin[0])).sum()))
        out[label] = data
    # One multiplicity per participant, reused in the probe and gallery roles.
    draws = np.random.default_rng(1731).multinomial(n, np.full(n, 1/n), 2000)
    intervals = {}
    for rule, thresholds in (("fixed", [.6, .6]), ("calibrated", cuts)):
        diff = {}
        for name in ("operational_fnmr", "conditional_fmr"):
            rates = []
            for x, cut in zip(scores, thresholds):
                if name == "operational_fnmr":
                    denied = ~(np.diagonal(x, axis1=1, axis2=2) >= cut)
                    rates.append(draws @ denied.mean(axis=0) / n)
                else:
                    eligible = ~eye & np.isfinite(x)
                    numer = (draws @ ((x >= cut) & eligible).sum(axis=0) * draws).sum(axis=1)
                    denom = (draws @ eligible.sum(axis=0) * draws).sum(axis=1)
                    rates.append(np.divide(numer, denom, out=np.full(len(draws), np.nan), where=denom>0))
            values = rates[1] - rates[0]
            ok = np.isfinite(values)
            diff[name] = {"B_minus_A_95pct": np.percentile(values[ok], [2.5, 97.5]).tolist() if ok.any() else None,
                          "defined_draws": int(ok.sum())}
        intervals[rule] = diff
    return {"results": out, "paired_percentiles": intervals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["development", "evaluation"])
    parser.add_argument("output", type=Path, help="fresh private directory under .runtime/perceptual/muct")
    parser.add_argument("--development-lock", type=Path)
    parser.add_argument("--lock-sha256")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(PILOT.resolve()):
        raise ValueError("supply a fresh private output directory")
    if digest(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError("source archive changed")
    pin = inputs()
    if args.stage == "evaluation":
        if not args.development_lock or digest(args.development_lock) != args.lock_sha256:
            raise ValueError("require a development lock and its independent digest")
        lock = json.loads(args.development_lock.read_bytes())
        if lock["inputs"] != pin:
            raise ValueError("code or inputs changed since development")
        cuts = lock["thresholds_AB"]
    subjects = [str(i) for i in range(200, 308)]
    people = sorted(partition(subjects)[args.stage])
    torch.set_num_threads(4)
    scores, reasons = score(people)
    if args.stage == "development":
        impostors = scores[:, :, ~np.eye(len(people), dtype=bool)]
        cuts = []
        for values in impostors:
            descending = np.sort(values[np.isfinite(values)])[::-1]
            cuts.append(_cutoff(descending, np.ones(len(descending))))
        lock = {"inputs": pin, "thresholds_AB": cuts}
    summary = summarize(scores, cuts) | {"stage": args.stage, "participants": len(people),
              "capture_reasons": reasons, "thresholds_AB": cuts}
    out.mkdir(mode=0o700)
    np.savez_compressed(out / "private-scores.npz", scores=scores, people=people)
    if args.stage == "development":
        (out / "lock.json").write_text(json.dumps(lock, indent=2, allow_nan=False) + "\n")
    (out / "aggregates.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(args.stage, len(people), "participants; aggregates saved")


if __name__ == "__main__":
    main()
