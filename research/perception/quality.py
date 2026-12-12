"""One-frame development-only calibration and selective reporting with frozen operating points."""
import csv
from hashlib import sha256
import json
from time import perf_counter_ns

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from research.reasoning.dependence import THRESHOLD, fit_score
from .quality_pixels import CACHE, FEATURES, FAMILIAR, PROBE, PANEL, ROOT, rows, times

RESULTS = ROOT / "results/phase4"
DESIGN = {"B": "score", "D": "additive", "F": "interaction",
          "grid": "grid", "quality_only": "quality"}
SELECTIVE = {"C": "B", "E": "D"}


def features(x, design):
    if design == "score":
        return x[..., :1]
    if design == "additive":
        return x
    if design == "interaction":
        return np.concatenate((x, x[..., :1] * x[..., 1:]), axis=-1)
    if design == "quality":
        return x[..., 1:]
    if design == "grid":
        return x[..., [0, -1]]
    raise ValueError("unknown design")


def cutoff(real):
    """Highest sensitivity at the empirical 1% false-positive budget, with conservative ties."""
    if not len(real) or not np.isfinite(real).all():
        raise ValueError("insufficient real calibration observations")
    boundary = np.sort(real)[::-1][len(real) // 100]
    return float(np.nextafter(boundary, np.inf))


def linear(x, params):
    # A BLAS matrix product and a single-row dot can straddle the last bit of a
    # calibrated order statistic. Use the same contiguous reduction for both.
    design = np.ascontiguousarray(features(x, params["design"]))
    return np.sum(design * params["weights"], axis=-1) + params["intercept"]


def fit_rules(train, calibration, primary_only=False):
    x, y = train
    z, labels = calibration
    target = np.repeat(y, x.shape[1])
    examples = x.reshape(-1, x.shape[-1])
    rules = {"A": dict(design="score", weights=[1.], intercept=0., cutoff=THRESHOLD)}
    for name, design in DESIGN.items():
        if primary_only and name not in ("B", "D"):
            continue
        _, params = fit_score(features(examples, design), target, features(z, design))
        values = linear(z, dict(params, design=design))
        rules[name] = dict(**params, design=design, cutoff=cutoff(values[labels == 0].ravel()))
    for name, parent in SELECTIVE.items():
        base = rules[parent]
        score = linear(z, base)
        margin = abs(score - base["cutoff"])
        minimum = float(np.sort(margin.ravel())[margin.size // 10])
        real = (labels[:, None] == 0) & (margin >= minimum)
        rules[name] = dict(base, center=base["cutoff"], minimum=minimum, cutoff=cutoff(score[real]))
    return rules


def predict(x, rule):
    score = linear(x, rule)
    keep = np.ones(score.shape, dtype=bool)
    if "minimum" in rule:
        keep = abs(score - rule["center"]) >= rule["minimum"]
    return score, np.where(keep, (score >= rule["cutoff"]).astype(int), -1)


def rate(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def decisions(y, pred, baseline):
    kept = pred >= 0
    real, fake = y == 0, y == 1
    fp, fn = int(((pred == 1) & real).sum()), int(((pred == 0) & fake).sum())
    nr, nf = int((kept & real).sum()), int((kept & fake).sum())
    return dict(scheduled=y.size, real_scored=nr, fake_scored=nf,
                real_unresolved=int(real.sum() - nr), fake_unresolved=int(fake.sum() - nf),
                false_alarms=fp, misses=fn, fpr=rate(fp, nr), fnr=rate(fn, nf),
                repaired_vs_A=int(((y != baseline) & (pred == y)).sum()),
                broken_vs_A=int(((y == baseline) & kept & (pred != y)).sum()),
                correct_withheld_vs_A=int(((y == baseline) & ~kept).sum()),
                errors_withheld_vs_A=int(((y != baseline) & ~kept).sum()))


def nll(s, y):
    return float(np.logaddexp(0., (1 - 2 * y) * s).mean())


def calibration_scores(y, s):
    p = expit(s)
    bins = np.minimum((10 * p).astype(int), 9)
    gap = np.bincount(bins.ravel(), weights=(p - y).ravel(), minlength=10)
    n = int(y.sum())
    auc = (rankdata(s)[y.ravel() == 1].sum() - n * (n + 1) / 2) / (n * (y.size - n))
    return dict(auc=float(auc), log_loss=nll(s, y), brier=float(((p - y) ** 2).mean()),
                ece10=float(abs(gap).sum() / y.size))


def equal_count_margin(score, center):
    order = np.argsort(abs(score - center).ravel(), kind="stable")
    keep = np.ones(score.size, dtype=bool)
    keep[order[:score.size // 10]] = False
    return keep.reshape(score.shape)


def assess(data, rules):
    x, label = data
    y = np.broadcast_to(label[:, None], x.shape[:2])
    predictions = {k: predict(x, rule) for k, rule in rules.items()}
    baseline = predictions["A"][1]
    report = {}
    for name, (score, output) in predictions.items():
        report[name] = decisions(y, output, baseline)
        if name not in SELECTIVE:
            report[name].update(calibration_scores(y, score))
        else:
            rule = rules[name]
            keep = equal_count_margin(score, rule["center"])
            matched = np.where(keep, score >= rule["cutoff"], -1)
            report[name]["matched"] = decisions(y, matched, baseline)
            report[name]["same_B"] = decisions(y, np.where(keep, predictions["B"][1], -1), baseline)
    # Interaction slopes may become negative out of domain. Count those extrapolations.
    w = rules["F"]["weights"]
    report["F"]["negative_slopes"] = int(((w[0] + x[..., 1:] @ w[x.shape[-1]:]) < 0).sum())
    return report


def grouped(data, conditions, pools, rules):
    x, labels = data
    stats = {}
    for name, cols in pools.items():
        stats[name] = assess((x[:, cols], labels), rules)
    for j, condition in enumerate(conditions):
        stats[condition] = assess((x[:, [j]], labels), rules)
    return stats


def replay(measurements, receipt, rules):
    """Locally join decisions to the same archived frames, never to unrelated transactions."""
    names = sorted({r["source_sha256"] for r in rows(ROOT / "results/robustness/paired.csv")
                    if r["panel"] == "comparison"})
    if receipt["panel_digest"] != sha256("".join(names).encode()).hexdigest():
        raise ValueError("panel mismatch")
    decisions = {k: predict(measurements, rules[k])[1] for k in "ABCDEF"}
    with (CACHE / "replay.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_sha256", "family", "severity", "community_logit", *decisions])
        for i, digest in enumerate(names):
            for j, name in enumerate(PANEL):
                family, _, level = name.partition("/")
                results = [("clear", "flag", "unknown")[d[i, j]] for d in decisions.values()]
                writer.writerow([digest, family, level or 0, measurements[i, j, 0], *results])


def resample(data, rng):
    x, y = data
    groups = [np.flatnonzero(y == c) for c in (0, 1)]
    selected = np.concatenate([rng.choice(g, len(g)) for g in groups])
    return x[selected], y[selected]


def contrasts(data, rules):
    x, labels = data
    y = np.broadcast_to(labels[:, None], x.shape[:2])
    outputs = {k: predict(x, rules[k]) for k in "BCDE"}
    results = {"log_loss_D_minus_B": nll(outputs["D"][0], y) - nll(outputs["B"][0], y)}
    for positive, negative in (("D", "B"), ("E", "C")):
        for cls, task in ((0, "fpr"), (1, "fnr")):
            a = outputs[positive][1][y == cls]
            b = outputs[negative][1][y == cls]
            key = f"{task}_{positive}_minus_{negative}"
            results[key] = (a[a >= 0] != cls).mean() - (b[b >= 0] != cls).mean()
            results[key + "_coverage"] = (a >= 0).mean() - (b >= 0).mean()
    return results


def bootstrap(train, calibration, transfer, rules):
    rng = np.random.default_rng(4041)
    point = contrasts(transfer, rules)
    draws = []
    for _ in range(500):
        fit = fit_rules(resample(train, rng), resample(calibration, rng), primary_only=True)
        draws.append(contrasts(resample(transfer, rng), fit))
    return {k: dict(delta=float(v), ci95=np.percentile([r[k] for r in draws], [2.5, 97.5]).tolist())
            for k, v in point.items()}


def shuffle(data, rules):
    """Preserve each condition's q distribution while removing correspondence to the source."""
    x, labels = data
    y = labels[:, None]
    rng = np.random.default_rng(4042)
    losses = []
    z = x.copy()
    for _ in range(200):
        z[..., 1:] = x[rng.permutation(len(x)), :, 1:]
        score = linear(z, rules["D"])
        losses.append(np.logaddexp(0., (1 - 2 * y) * score).mean(axis=0))
    return dict(zip(PROBE, np.mean(losses, axis=0).tolist()))


def main():
    with np.load(CACHE / "measurements.npz", allow_pickle=False) as data:
        receipts = json.loads(str(data["receipts"]))
        train, calibration, fresh, historical = [(data[k], data[k + "_label"]) for k in
                                               ("fit", "calibration", "fresh", "historical")]
    rules = fit_rules(train, calibration)
    replay(historical[0], receipts["historical"], rules)
    direct = cutoff(calibration[0][calibration[1] == 0, :, 0].ravel())
    for x, _ in (calibration, fresh, historical):
        if not np.array_equal(x[..., 0] >= direct, predict(x, rules["B"])[1]):
            raise ValueError("score-only cutoff diverges from direct rank")
    transfer = fresh[0][:, 3:], fresh[1]
    costs = {}
    for name in ("A", "B", "C", "D", "E", "F"):
        elapsed = []
        for frame in fresh[0].reshape(-1, fresh[0].shape[-1]):
            start = perf_counter_ns()
            predict(frame, rules[name])
            elapsed.append((perf_counter_ns() - start) / 1e6)
        costs[name] = times(elapsed)
    report = dict(inputs=receipts, feature_order=["original_logit", *FEATURES], rules=rules,
                  raw_equivalent_cutoff=direct, decision_cost=costs,
                  calibration=assess(calibration, rules),
                  fresh=grouped(fresh, PROBE, {"familiar": slice(0, 3), "transfer": slice(3, 6)}, rules),
                  historical=grouped(historical, PANEL, {"pooled": slice(None)}, rules),
                  D_shuffled_log_loss=shuffle(fresh, rules),
                  transfer_refit_bootstrap=bootstrap(train, calibration, transfer, rules))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "quality.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
