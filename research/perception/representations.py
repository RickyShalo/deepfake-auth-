"""Diagnostic linear readouts on source-disjoint development data and matched geometry."""
import json
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import solve

from .distributions import auc_matrix, bootstrap_weights, interval, sample_auc, panel
from .features import CACHE, OUTPUT, CUTOFF, CONDITIONS


def centered_gram(x):
    # U-center pairwise linear similarities, ignoring the inflated self-pairs.
    x = np.asarray(x, dtype=float)
    x = x - x.mean(axis=0)
    gram = x @ x.T
    np.fill_diagonal(gram, 0.)
    n = len(gram)
    sums = gram.sum(axis=1) / (n-2)
    gram -= sums[:, None] + sums[None, :] - sums.sum() / (n-1)
    np.fill_diagonal(gram, 0.)
    return gram


def cka(x, z):
    a, b = centered_gram(x), centered_gram(z)
    size = np.linalg.norm(a)*np.linalg.norm(b)
    return float((a*b).sum()/size) if size > 1e-12 else None


def cosine(x, z):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)) @ (z / np.linalg.norm(z, axis=1, keepdims=True)).T


def geometry(reference, probe):
    # A scalar has only two directions. Do not report sign ties as item retrieval.
    cosine_mean = retrieved = None
    if reference.shape[1] > 1:
        similarities = cosine(probe, reference)
        cosine_mean = float(np.diag(similarities).mean())
        target = np.diag(similarities).copy()
        np.fill_diagonal(similarities, -np.inf)
        retrieved = int(np.sum(target > similarities.max(axis=1)))
    return dict(cka=cka(reference, probe),
                real_cka=cka(reference[:64], probe[:64]), fake_cka=cka(reference[64:], probe[64:]),
                mean_paired_cosine=cosine_mean, retrieved=retrieved,
                centered_energy=float(probe.var(axis=0).sum()))


def fit(x, y):
    """Centered ridge, with penalty proportional to the total standardized energy."""
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-10] = 1.
    z = (x-mean)/std
    target = y-y.mean()
    gram = z.T @ z
    gram.flat[::len(gram)+1] += .01*np.trace(gram)
    weight = solve(gram, z.T @ target, assume_a="pos") / std
    return weight, y.mean()-mean @ weight


def extract(data):
    result = {k: data[k].astype(float) for k in ("logit", "block0", "block1", "block6", "block12", "cls")}
    for prefix in ("native", "input"):
        features = data[prefix+"_haar"].astype(float)
        for i, name in enumerate(("fine", "middle", "coarse")):
            result[f"{prefix}_{name}"] = features[:, i]
        result[prefix+"_all"] = features.reshape(len(features), -1)
    return result


def evaluate_readouts(inputs, train_label, weights):
    report = {}
    for name in inputs["clean"]:
        examples = {family: v[name][-128:] for family, v in inputs.items()}
        summary = {family: geometry(examples["clean"], x) for family, x in examples.items()}
        for condition, count in (("clean_fit", 1), ("mixed_fit", 3)):
            x = np.concatenate([inputs[k][name][:384] for k in list(inputs)[:count]])
            y = np.tile(train_label, count)
            t = perf_counter()
            w, b = fit(x, y)
            fit_ms = (perf_counter()-t)*1000
            for family, z in examples.items():
                scores = z @ w+b
                matrix = auc_matrix(*scores.reshape(2, 64))
                raw = auc_matrix(*inputs[family]["logit"][-128:].reshape(2, 64))
                summary[family][condition] = dict(
                    auc=float(matrix.mean()), auc_ci=interval(sample_auc(matrix, weights)),
                    delta_vs_raw_ci=interval(sample_auc(matrix-raw, weights)),
                    bytes=w.nbytes+8, fit_ms=fit_ms)
        report[name] = summary
    return report


def primary_refit(inputs, labels, draws=300):
    # One source index selects all three renditions. Assessment is resampled independently.
    rng = np.random.default_rng(409)
    fit_data = np.stack([inputs[k]["cls"][:384] for k in list(inputs)[:3]])
    probe = inputs["dim_capture"]["cls"][-128:]
    raw = auc_matrix(*inputs["dim_capture"]["logit"][-128:].reshape(2, 64))
    results = []
    for _ in range(draws):
        idx = np.r_[rng.integers(192, size=192), rng.integers(192, 384, size=192)]
        w, b = fit(fit_data[:, idx].reshape(-1, probe.shape[1]), np.tile(labels[idx], 3))
        matrix = auc_matrix(*(probe @ w + b).reshape(2, 64))
        pairs = np.ix_(rng.integers(64, size=64), rng.integers(64, size=64))
        results.append([matrix[pairs].mean(), (matrix-raw)[pairs].mean()])
    a, d = np.asarray(results).T
    return dict(refits=draws, dim_cls_auc_ci=interval(a), delta_vs_raw_ci=interval(d))


def paired_faces(clean, changed, fake_flags, seed=410):
    before, after = clean["embedding"][:, 0], changed["embedding"]
    support = np.isfinite(before[:, 0]) & np.isfinite(after[:, 0, 0])
    poses = changed["pose"][support]-clean["pose"][support]
    labels = changed["label"][-128:][support]
    summary = dict(scheduled=len(before), localized=int(np.isfinite(after[:, 0, 0]).sum()),
                   common=int(support.sum()), roll_mae_degrees=float(abs(poses[:, 0]).mean()),
                   nose_mae_eye_spacings=float(abs(poses[:, 1]).mean()),
                   rgb_rms=float(changed["pixel_rmse"].mean()))
    for i, condition in enumerate(("relocated", "fixed_clean_box")):
        sim = cosine(after[support, i], before[support])
        matched = np.diag(sim)
        correct = sim.argmax(1) == np.arange(len(sim))
        missed = (labels == 1) & ~fake_flags[support]
        summary[condition] = dict(
            average_cosine=float(matched.mean()), below_point60=int((matched < .60).sum()),
            retrieved=int(correct.sum()), synthesis_missed=int(missed.sum()),
            retrieved_despite_miss=int((correct & missed).sum()),
            above_point60_despite_miss=int(((matched >= .60) & missed).sum()))
    difference = np.einsum("ij,ij->i", after[support, 1]-after[support, 0], before[support])
    rng = np.random.default_rng(seed)
    summary["fixed_minus_relocated_mean_ci"] = interval(
        rng.choice(difference, size=(2000, len(difference))).mean(axis=1))
    return summary


def main():
    keys, archive = panel()
    inputs, observations, checks = {}, {}, {}
    weights = bootstrap_weights()
    for family, severity in CONDITIONS:
        with np.load(CACHE / f"{family}.npz") as saved:
            data = dict(saved)
        if data["key"][-128:].tolist() != keys or data["label"][-128:].tolist() != [0]*64+[1]*64:
            raise ValueError("unmatched historical panel")
        if family == "clean":
            train_keys = data["key"][:384]
            labels = data["label"][:384]
            if set(keys) & set(train_keys) or labels.tolist() != [0]*192+[1]*192:
                raise ValueError("overlap or missing class")
            clean = data
        elif family != "message_copy" and not np.array_equal(data["key"][:-128], train_keys):
            raise ValueError("unpaired training sources")
        rows = archive[family, severity]
        logits = np.array([float(rows[k]["community_logit"]) for k in keys])
        max_error = float(abs(data["logit"][-128:, 0]-logits).max())
        flags = logits >= CUTOFF
        if max_error >= .002 or not np.array_equal(data["logit"][-128:, 0] >= CUTOFF, flags):
            raise ValueError(f"logit mismatch {max_error}")
        localized = [r == "1" for r in (rows[k]["localized"] for k in keys)]
        if not np.array_equal(localized, np.isfinite(data["pose"][:, 0])):
            raise ValueError("localization mismatch")
        checks[family] = dict(max_logit_error=max_error,
                              max_input_roundoff=float(data["normalization_error"].max()))
        observations[family] = paired_faces(clean, data, flags)
        inputs[family] = extract(data)
    readouts = evaluate_readouts(inputs, labels, weights)
    refit = primary_refit(inputs, labels)
    with np.load(CACHE / "cost.npz") as cost:
        timings = {k: dict(n=len(cost[k]), median_p95=np.percentile(cost[k], [50, 95]).tolist())
                   for k in cost if k.endswith("_ms")}
        timings.update(device=str(cost["device"]), peak_rss_bytes=int(cost["rss"]) *
                       (1 if sys.platform == "darwin" else 1024))
    report = dict(scores=readouts, paired=observations, primary=refit, parity=checks, costs=timings)
    (OUTPUT / "representations.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
