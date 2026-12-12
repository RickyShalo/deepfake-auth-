"""Calibrate and evaluate fixed multi-view memories offline on the original person split."""
import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO, StringIO
import json
import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from research.perceptual.cohort import partition
from research.perceptual.metrics import _distribution, _interval, _ranking, _rates


ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / ".runtime"
TRANSFER = ROOT / "results/perceptual/vidtimit-development-lock.json"
METHODS = ("A", "B", "C", "C_swap")
PAIRS = (("B", "A"), ("C", "A"), ("C", "B"), ("C", "C_swap"))
BENCHMARKS = (*METHODS, "compact_C")
FILES = ("docs/VIEW_MEMORY_PROTOCOL.md", "research/view_memory/study.py", "research/view_memory/acquire.py", "research/view_memory/fetch.py",
         "research/perceptual/encoder.py", "research/perceptual/metrics.py", "research/perceptual/cohort.py",
         "face_utils.py", "detector_runtime.py", "results/validation/weights.json", "requirements.txt")


def unit(vector):
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    if np.any(length == 0):
        raise ValueError("zero-length vector cannot define a cosine direction")
    return vector / length


def memory(method, vectors, yaw):
    if method == "A":
        return unit(vectors.mean(axis=0)), None
    if method == "B":
        return unit(vectors), None
    if method == "compact_C":
        # Measured enrollment yaws increase strictly in the registered slot order.
        if not np.all(np.diff(yaw) > 0):
            raise ValueError("expected ordered distinct yaw labels for compact memory")
        references = unit(vectors)
        pair_means = (references[:-1] + references[1:]) * np.float32(.5)
        boundaries = (yaw[:-2].astype(np.float64) + yaw[2:]) / 2
        return pair_means, boundaries
    if method in ("C", "C_swap"):
        labels = yaw.copy()
        if method == "C_swap":
            order = np.argsort(yaw, kind="stable")
            labels[order] = yaw[order[::-1]]
        return unit(vectors), labels
    raise ValueError("unknown method")


def similarity(method, stored, probe, pose):
    references, labels = stored
    if method == "A":
        return float(references @ probe)
    if method == "B":
        return float(np.partition(references @ probe, -2)[-2:].mean())
    if method == "compact_C":
        return float(references[np.searchsorted(labels, pose, side="left")] @ probe)
    # Resolve equal distances by the original enrollment slot, before reading identity scores.
    nearest = np.argsort(np.abs(labels.astype(np.float64) - float(pose)), kind="stable")[:2]
    return float((references[nearest] @ probe).mean())


def percentiles(samples):
    if not samples:
        return None
    median, p95 = np.percentile(samples, [50, 95])
    return dict(median=float(median), p95=float(p95), measurements=len(samples))


def validate(data):
    gallery, probes = data["gallery"], data["probe"]
    n = len(data["people"])
    k = len(data["targets"])
    if (gallery.shape != (n, 5, 512) or probes.shape != (n, 2, k, 512)
            or data["familiar"].shape != (k,) or data["familiar"].dtype != bool
            or k != 9 or not np.allclose(data["targets"], np.linspace(-.30, .30, 9), atol=1e-7, rtol=0)
            or not np.array_equal(data["familiar"], np.arange(k) % 2 == 0)):
        raise ValueError("unexpected observation schedule")
    for vectors, yaw, nominal in ((gallery, data["gallery_yaw"], data["targets"][::2]),
                                  (probes, data["probe_yaw"], data["targets"])):
        available = np.isfinite(vectors).all(axis=-1)
        if (vectors.dtype != np.float32 or yaw.shape != available.shape or np.isinf(vectors).any()
                or np.isinf(yaw).any() or not np.array_equal(available, np.isfinite(vectors).any(axis=-1))
                or not np.array_equal(available, np.isfinite(yaw))):
            raise ValueError("expected paired finite embeddings/yaw or entire missing slot")
        if np.any(np.round(np.abs(yaw - nominal), 12)[available] > .0375):
            raise ValueError("measured yaw falls outside its scheduled slot")
        if not np.allclose(np.linalg.norm(vectors[available], axis=-1), 1, atol=1e-4, rtol=0):
            raise ValueError("nonunit FaceNet embedding")


def score(data):
    validate(data)
    gallery, probes = data["gallery"], data["probe"]
    poses = data["gallery_yaw"].astype(np.float32)
    probe_poses = data["probe_yaw"].astype(np.float32)
    n, visits, k, _ = probes.shape
    enrolled = np.isfinite(poses).all(axis=-1)
    scores = np.full((4, n, visits, k, n), np.nan, dtype=np.float64)
    compact_scores = np.full_like(scores[0], np.nan)
    memories = {m: {} for m in BENCHMARKS}
    enroll_us = {m: [] for m in BENCHMARKS}
    match_us = {m: [] for m in BENCHMARKS}
    payload = {}
    for g in np.flatnonzero(enrolled):
        for i in range(len(BENCHMARKS)):
            m = BENCHMARKS[(i+g) % len(BENCHMARKS)]
            memory(m, gallery[g], poses[g])  # warm before timing
            start = perf_counter_ns()
            stored = memory(m, gallery[g], poses[g])
            enroll_us[m].append((perf_counter_ns() - start)/1000)
            memories[m][g] = stored
            payload[m] = sum(x.nbytes for x in stored if x is not None)
    within = []
    for g in np.flatnonzero(enrolled):
        refs = memories["B"][g][0]
        within.extend((refs @ refs.T)[np.triu_indices(len(refs), 1)])
    between = []
    for h, g in zip(*np.triu_indices(n, 1)):
        if enrolled[h] and enrolled[g]:
            between.extend((memories["B"][h][0] @ memories["B"][g][0].T).ravel())

    counter = 0
    brackets = []
    for owner, visit, slot in zip(*np.nonzero(np.isfinite(probe_poses))):
        p, y = unit(probes[owner, visit, slot]), probe_poses[owner, visit, slot]
        for g in np.flatnonzero(enrolled):
            for step in range(len(BENCHMARKS)):
                idx = (counter + step) % len(BENCHMARKS)
                m = BENCHMARKS[idx]
                stored = memories[m][g]
                start = perf_counter_ns()
                value = similarity(m, stored, p, y)
                match_us[m].append((perf_counter_ns() - start)/1000)
                if m == "compact_C":
                    compact_scores[owner, visit, slot, g] = value
                else:
                    scores[idx, owner, visit, slot, g] = value
            if g == owner:
                nearest = np.argsort(np.abs(poses[g].astype(np.float64) - float(y)), kind="stable")[:2]
                labels = poses[g, nearest]
                brackets.append((slot, labels.min() <= y <= labels.max()))
            counter += 1
    ok = np.isfinite(scores[0])
    if not all(np.array_equal(np.isfinite(s), ok) for s in scores):
        raise ValueError("mismatched coverage")
    if any(np.any(scores[1][ok] + 5e-7 < s[ok]) for s in scores[2:]):
        raise ValueError("top-two score cannot be less than a selected two-view score")
    def spread(values):
        return dict(count=len(values), mean=float(np.mean(values)), sd=float(np.std(values))) if values else None
    resultant = np.linalg.norm(gallery[enrolled].mean(axis=1), axis=-1).tolist() if enrolled.any() else []
    geometry = dict(gallery_mean_resultant=spread(resultant), enrollment_within_person_cosine=spread(within), enrollment_between_person_cosine=spread(between),
                    genuine_nearest_pair_brackets_yaw={
                        label: dict(claims=len(sub), bracketed=sum(bool(b) for b in sub))
                        for label, mask in (("familiar", data["familiar"]), ("intermediate", ~data["familiar"]))
                        if (sub := [b for slot, b in brackets if mask[slot]])})
    timing = {m: dict(template_build_us=percentiles(enroll_us[m]), single_claim_us=percentiles(match_us[m]),
                      retained_numeric_bytes=payload.get(m)) for m in BENCHMARKS}
    coverage = dict(people=n, complete_galleries=int(enrolled.sum()), enrolled_views=int(np.isfinite(poses).sum()),
                    enrollment_slots=n*5, probe_slots=n*visits*k, usable_probes=int(np.isfinite(probe_poses).sum()),
                    galleries_by_usable_view_count=np.bincount(np.isfinite(poses).sum(axis=-1), minlength=6).tolist())
    return scores, coverage, geometry, timing, compact_scores


def fit(scores):
    impostor = ~np.eye(scores.shape[1], dtype=bool)
    cuts = {}
    for method, values in zip(METHODS, scores):
        pooled = values.transpose(0, 3, 1, 2)[impostor]
        ordered = np.sort(pooled[np.isfinite(pooled)])[::-1]
        if not len(ordered):
            raise ValueError("no scored development impostors")
        # Stop at first score whose inclusion would exceed floor(n / 100).
        cuts[method] = float(np.nextafter(np.float64(ordered[len(ordered)//100]), np.inf))
    return cuts


def stratum(scores, thresholds, draws, intervals):
    n = scores.shape[1]
    genuine = np.broadcast_to(np.eye(n, dtype=bool)[:, None, None, :], scores.shape[1:])
    common = np.isfinite(scores[0])
    rules = {"fixed": dict.fromkeys(METHODS, .60), "development": thresholds}
    result, replicates, changes = {}, {}, {}
    for m, values in zip(METHODS, scores):
        valid, y = values[common], genuine[common]
        weights = np.ones(len(valid))
        res = _ranking(valid, y, weights)
        for name, mask in (("genuine", y), ("impostor", ~y)):
            res[name] = _distribution(valid[mask], weights[mask])
        diagonal = np.diagonal(values, axis1=0, axis2=3).transpose(2, 0, 1)
        runner_up = np.where(common & ~genuine, values, -np.inf).max(axis=-1)
        margin = diagonal - runner_up
        finite_margin = margin[np.isfinite(margin)]
        res["owner_margin"] = _distribution(finite_margin, np.ones(len(finite_margin)))
        for label, cutoffs in rules.items():
            cut = cutoffs[m]
            accept = values >= cut
            rates = _rates(values, cut, np.ones(values.shape), genuine)
            fp = np.nonzero(accept & ~genuine)
            rates["tail_probe_people"] = len(np.unique(fp[0]))
            rates["tail_gallery_people"] = len(np.unique(fp[-1]))
            res[label] = rates
            if intervals:
                # Aggregate within person/ordered person pair before multinomial resampling.
                denied = (~accept & genuine).sum(axis=(1, 2, 3))
                total_genuine = genuine.sum(axis=(1, 2, 3))
                fpos = (accept & ~genuine).sum(axis=(1, 2))
                totals = (common & ~genuine).sum(axis=(1, 2))
                comparison_weights = lambda matrix: ((draws @ matrix) * draws).sum(axis=1)
                fmr_denom = comparison_weights(totals)
                fmr = np.divide(comparison_weights(fpos), fmr_denom, where=fmr_denom > 0,
                                out=np.full(len(draws), np.nan))
                replicates[label, m] = {"operational_fnmr": (draws @ denied) / (draws @ total_genuine),
                                        "conditional_fmr": fmr}
        result[m] = res
    for label, cutoffs in (rules | {"same_C_cut": dict(thresholds, C_swap=thresholds["C"])}).items():
        changes[label] = {}
        for m, control in PAIRS:
            if label == "same_C_cut" and (m, control) != ("C", "C_swap"):
                continue
            x = scores[METHODS.index(m)] >= cutoffs[m]
            ref = scores[METHODS.index(control)] >= cutoffs[control]
            right, old_right = x == genuine, ref == genuine
            cells = {}
            for name, mask in (("genuine", genuine), ("impostor", ~genuine)):
                cells[name] = dict(repaired=int((mask & right & ~old_right).sum()),
                                   regressed=int((mask & ~right & old_right).sum()),
                                   both_correct=int((mask & right & old_right).sum()),
                                   both_wrong=int((mask & ~right & ~old_right).sum()))
            if intervals and label in rules:
                cells["paired_intervals"] = {name: _interval(vals - replicates[label, control][name])
                                             for name, vals in replicates[label, m].items()}
            changes[label][f"{m}_minus_{control}"] = cells
    if intervals:
        for m in METHODS:
            result[m]["development"]["conditional_fmr_interval"] = _interval(replicates["development", m]["conditional_fmr"])
    return dict(methods=result, paired=changes)


def analyze(scores, targets, familiar, thresholds):
    n = scores.shape[1]
    rng = np.random.default_rng(1731)
    draws = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), 2000)])
    masks = {"all": np.ones(len(targets), bool), "familiar": familiar, "intermediate": ~familiar}
    masks.update({f"target_{target:g}": targets == target for target in targets})
    return {name: stratum(scores[:, :, :, mask, :], thresholds, draws, name in ("all", "familiar", "intermediate", "target_0"))
            for name, mask in masks.items() if mask.any()}


def registered():
    return {"files": {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in FILES},
            "versions": {p: version(p) for p in ("numpy", "scipy", "torch", "torchvision", "facenet-pytorch", "pillow")}}


def roster(stage):
    baseline = json.loads(TRANSFER.read_bytes())
    raw = (PRIVATE / "perceptual/vidtimit/manifest.csv").read_bytes()
    if sha256(raw).hexdigest() != baseline["selection_manifest_sha256"]:
        raise ValueError("original participant assignment manifest changed")
    rows = csv.DictReader(StringIO(raw.decode("utf-8")))
    return sorted(partition(r["subject"] for r in rows)[stage])


def run(stage, source, output, lock_path=None, lock_hash=None):
    from research.view_memory.acquire import configuration as acquisition_config

    source, output = source.resolve(), output.resolve()
    if output.exists() or not all(p.is_relative_to(PRIVATE) for p in (source, output)):
        raise ValueError("use a private input and a fresh private output directory")
    pins = registered()
    if stage == "evaluation":
        if not lock_path or not lock_hash:
            raise ValueError("evaluation needs a separately recorded development lock")
        raw = lock_path.read_bytes()
        if sha256(raw).hexdigest() != lock_hash:
            raise ValueError("development lock digest mismatch")
        lock = json.loads(raw)
        if lock.get("stage") != "development" or pins != lock["registered"]:
            raise ValueError("measurement or protocol changed since development")
    raw = source.read_bytes()
    digest = sha256(raw).hexdigest()
    receipt = json.loads((source.parent / "receipt.json").read_bytes())
    if (receipt["stage"] != stage or receipt["observations_sha256"] != digest
            or receipt["development_lock_sha256"] != lock_hash or receipt["config"] != acquisition_config()):
        raise ValueError("acquisition evidence or development lock mismatch")
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        if f["people"].tolist() != roster(stage):
            raise ValueError("input roster/order differs from the frozen Phase 1B split")
        if not np.array_equal(f["gallery_targets"], f["targets"][::2]):
            raise ValueError("unexpected gallery selection targets")
        data = {k: f[k] for k in ("people", "gallery", "gallery_yaw", "probe", "probe_yaw", "targets", "familiar")}
    scores, coverage, geometry, timing, compact = score(data)
    if stage == "development":
        cuts = fit(scores)
        lock = dict(stage="development", thresholds=cuts, observations_sha256=digest, registered=pins)
    else:
        if lock["observations_sha256"] == digest:
            raise ValueError("development/evaluation input reused")
        cuts = lock["thresholds"]
    finite = np.isfinite(compact)
    if not np.array_equal(np.isfinite(scores[2]), finite):
        raise ValueError("compact C coverage differs from the reference")
    discrepancy = np.abs(compact[finite] - scores[2][finite])
    compact_check = dict(scored=int(finite.sum()), max_absolute_score_error=float(discrepancy.max()) if discrepancy.size else None,
                         over_tolerance=int((discrepancy > 5e-7).sum()),
                         mismatched_acceptances={r: int(((compact >= t) != (scores[2] >= t)).sum())
                                                 for r, t in (("fixed", .6), ("development", cuts["C"]))})
    summary = dict(stage=stage, thresholds=cuts, coverage=coverage, geometry=geometry, timing=timing,
                   timing_host=dict(platform=platform.platform(), numpy=np.__version__),
                   compact_C_check=compact_check,
                   strata=analyze(scores, data["targets"], data["familiar"], cuts))
    if stage == "development":
        # Delete the same person from both probe and gallery roles before recalibration.
        refits = []
        for i in range(scores.shape[1]):
            reduced = np.delete(np.delete(scores, i, axis=1), i, axis=-1)
            if np.any(np.isfinite(reduced[0].transpose(0, 3, 1, 2)[~np.eye(reduced.shape[1], dtype=bool)])):
                refits.append(fit(reduced))
        summary["delete_one_cutoff_range"] = {m: dict(defined=len(refits), minimum=min(r[m] for r in refits),
                                                       maximum=max(r[m] for r in refits)) if refits else None
                                              for m in METHODS}
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "complete"
        work.mkdir(mode=0o700)
        np.savez_compressed(work / "scores.npz", people=data["people"], targets=data["targets"],
                            familiar=data["familiar"], scores=scores, compact_C=compact)
        (work / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
        if stage == "development":
            (work / "lock.json").write_text(json.dumps(lock, allow_nan=False, indent=2) + "\n")
        work.rename(output)
    print(stage, coverage)
    if stage == "development":
        print("Development lock SHA-256", sha256((output / "lock.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["development", "evaluation"])
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--lock", type=Path)
    cli.add_argument("--lock-sha256")
    args = cli.parse_args()
    os.umask(0o077)
    run(args.stage, args.input, args.output, args.lock, args.lock_sha256)
