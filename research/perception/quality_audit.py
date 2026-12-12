"""Independent score reproduction and post-primary support diagnostics, private rows stay local."""
import json

import numpy as np
from scipy.special import expit

from .quality_pixels import CACHE, PROBE, ROOT

RESULTS = ROOT / "results/phase4"


def newton_fit(x, labels):
    """Minimize sum of logistic losses plus half the squared standardized slope norm."""
    x = x.reshape(-1, x.shape[-1])
    y = np.repeat(labels, len(x) // len(labels))
    mu, sd = x.mean(axis=0), x.std(axis=0)
    z = np.column_stack((np.ones(len(x)), (x - mu) / sd))
    penalty = np.eye(z.shape[1])
    penalty[0, 0] = 0
    beta = np.zeros(z.shape[1])
    for _ in range(40):
        p = expit(z @ beta)
        gradient = z.T @ (p - y) + penalty @ beta
        curvature = z.T @ ((p * (1 - p))[:, None] * z) + penalty
        step = np.linalg.solve(curvature, gradient)
        beta -= step
        if np.max(abs(step)) < 1e-10:
            weights = beta[1:] / sd
            return weights, beta[0] - weights @ mu
    raise ArithmeticError("calibration failed to converge")


def count(y, selected, flags):
    nr, nf = int(selected[y == 0].sum()), int(selected[y == 1].sum())
    return dict(real_scored=nr, fake_scored=nf, false_alarms=int((selected & flags)[y == 0].sum()),
                misses=int((selected & ~flags)[y == 1].sum()))


def threshold(real):
    k = real.size - 1 - real.size // 100
    return np.partition(real.ravel(), k)[k]


def loss(s, y):
    # Stable piecewise formulation independent of the logaddexp implementation.
    return np.maximum(s, 0.) - s * y[:, None] + np.log1p(np.exp(-abs(s)))


def verify(data, reference):
    errors = []
    checked = 0
    for arm, selective, cols in (("B", "C", slice(0, 1)), ("D", "E", slice(None))):
        w, b = newton_fit(data["fit"][..., cols], data["fit_label"])
        labels = data["calibration_label"]
        calibrated = data["calibration"][..., cols] @ w + b
        full = threshold(calibrated[labels == 0])
        margin = abs(calibrated - full)
        rank = margin.size // 10
        floor = np.partition(margin.ravel(), rank)[rank]
        retained = (labels[:, None] == 0) & (margin >= floor)
        selective_point = threshold(calibrated[retained])
        for key, regions in (("fresh", {"transfer": slice(3, 6), "familiar": slice(0, 3)}),
                             ("historical", {"pooled": slice(None)})):
            for split, parts in regions.items():
                y = data[key + "_label"]
                s = data[key][:, parts, cols] @ w + b
                saved = reference[key][split]
                errors.append(abs(float(loss(s, y).mean()) - saved[arm]["log_loss"]))
                observed = {arm: count(y, np.ones(s.shape, bool), s > full),
                            selective: count(y, abs(s - full) >= floor, s > selective_point)}
                for method, expected in observed.items():
                    for field, value in expected.items():
                        if saved[method][field] != value:
                            raise ArithmeticError(f"disagreement: {split} {method} {field}")
                        checked += 1
    if max(errors) > 1e-6:
        raise ArithmeticError("mean log loss differs")
    return dict(counts_checked=checked, loss_cells=len(errors), max_mean_loss_difference=max(errors))


def distances(x, center, inverse):
    difference = x - center
    return np.sum((difference @ inverse) * difference, axis=-1)


def support_audit(data, rules):
    fit = data["fit"][..., 1:]
    fit = fit.reshape(-1, fit.shape[-1])
    center = fit.mean(axis=0)
    precision = np.linalg.pinv(np.cov(fit.T))
    calibration = distances(data["calibration"][..., 1:], center, precision)
    distance_limit = np.sort(calibration.ravel())[-(calibration.size // 10) - 1]

    def measure(x, y):
        score = x[..., :1] @ rules["B"]["weights"] + rules["B"]["intercept"]
        adjusted = x @ rules["D"]["weights"] + rules["D"]["intercept"]
        positive = score >= rules["B"]["cutoff"]
        q = x[..., 1:]
        off_scale = ((q < fit.min(axis=0)) | (q > fit.max(axis=0))).any(axis=-1)
        shift = distances(q, center, precision)
        contribution = q @ rules["D"]["weights"][1:]
        summary = dict(exceeds_fit_range=int(off_scale.sum()), median_distance=float(np.median(shift)),
                       mean_quality_term=float(contribution.mean()), sd_quality_term=float(contribution.std()),
                       mean_fake_probability_B=float(expit(score[y == 1]).mean()),
                       mean_fake_probability_D=float(expit(adjusted[y == 1]).mean()))
        selectors = {"support": distance_limit - shift,
                     "score_margin": abs(score - rules["C"]["center"]) - rules["C"]["minimum"],
                     "quality_margin": abs(adjusted - rules["E"]["center"]) - rules["E"]["minimum"]}
        for name, confidence in selectors.items():
            order = np.argsort(confidence.ravel(), kind="stable")
            matched = np.ones(confidence.size, bool)
            matched[order[:confidence.size // 10]] = False
            summary[name] = dict(frozen=count(y, confidence >= 0, positive),
                                 matched=count(y, matched.reshape(positive.shape), positive))
        return summary

    x, labels = data["fresh"], data["fresh_label"]
    result = dict(limit=float(distance_limit), familiar=measure(x[:, :3], labels),
                  transfer=measure(x[:, 3:], labels),
                  historical=measure(data["historical"], data["historical_label"]))
    for index, name in enumerate(PROBE):
        result[name] = measure(x[:, [index]], labels)
    return result


def fixed_intervals(data, rules):
    x, y = data["fresh"], data["fresh_label"]
    b = x[..., :1] @ rules["B"]["weights"] + rules["B"]["intercept"]
    d = x @ rules["D"]["weights"] + rules["D"]["intercept"]
    paired = loss(d, y) - loss(b, y)
    rng = np.random.default_rng(4043)
    draws = np.concatenate([rng.choice(np.flatnonzero(y == k), (2000, (y == k).sum()))
                            for k in (0, 1)], axis=1)
    results = {}
    for key, cols in [*enumerate(PROBE), (slice(0, 3), "familiar"), (slice(3, 6), "transfer")]:
        values = paired[:, key].reshape(len(y), -1).mean(axis=1)
        results[cols] = dict(delta=float(values.mean()),
                             ci95=np.percentile(values[draws].mean(axis=1), [2.5, 97.5]).tolist())
    return results


def low_false_alarm_ranks(data, rules):
    """Retrospective ROC counts. No threshold or fitted rule is produced."""
    report = {}
    for label, panel, cols in (("familiar", "fresh", slice(0, 3)), ("transfer", "fresh", slice(3, 6)),
                               ("jpeg60", "fresh", [4]), ("historical", "historical", slice(None))):
        y = data[panel + "_label"]
        x = data[panel][:, cols]
        q = x[..., 1:]
        designs = dict(B=x[..., :1], D=x, F=np.concatenate([x, x[..., :1] * q], axis=-1),
                       grid=x[..., [0, -1]])
        result = {}
        for name, features in designs.items():
            score = features @ rules[name]["weights"] + rules[name]["intercept"]
            real = np.sort(score[y == 0].ravel())
            outranking = len(real) - np.searchsorted(real, score[y == 1], side="left")
            result[name] = dict(above_all=int((outranking == 0).sum()),
                                within_one_percent=int((outranking <= len(real) // 100).sum()),
                                real_budget=len(real) // 100)
        report[label] = result
    return report


def main():
    reference = json.loads((RESULTS / "quality.json").read_text())
    with np.load(CACHE / "measurements.npz", allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files if k != "receipts"}
    report = dict(independent=verify(data, reference), support=support_audit(data, reference["rules"]),
                  fixed_log_loss_D_minus_B=fixed_intervals(data, reference["rules"]),
                  retrospective_ranks=low_false_alarm_ranks(data, reference["rules"]))
    (RESULTS / "quality-audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
