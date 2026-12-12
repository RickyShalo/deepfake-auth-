"""Matched full-coverage readout and one-dimensional probability calibration."""
import json

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score

from research.perception.features import CUTOFF
from research.perception.quality import cutoff
from research.perception.representations import fit
from research.perception.residual import DECILES, nonlinear, resample
from research.perception.transfer import auc, load as old_data
from research.reasoning.dependence import fit_score, losses
from .pixels import CONDITIONS, OUT, ROOT, TOKEN, load

REGIONS = {k: slice(i, i+1) for i, k in enumerate(CONDITIONS)}
REGIONS.update(familiar=slice(0, 3), omitted=slice(3, 5))


def linear(x, w, b):
    return np.sum(np.ascontiguousarray(x)*w, axis=-1) + b


def logistic(train, y):
    _, params = fit_score(train, y, train)
    return np.asarray(params["weights"]), params["intercept"]


def readouts(train, frames):
    """One prediction per row. Fit uses all three paired versions of each source."""
    x, y = train
    y = np.repeat(y, x.shape[1])
    x = x.reshape(len(y), -1)
    score = frames[:, 0]
    yield "shipped", score
    yield "scalar", score
    yield "additive", linear(frames[:, :8], *logistic(x[:, :8], y))
    yield "token", linear(frames[:, TOKEN], *fit(x[:, TOKEN], y))
    centers = np.quantile(x[:, 0], DECILES)
    width = x[:, 0].std()/4
    coefs = fit(nonlinear(x[:, 0], centers, width), y)
    yield "nonlinear", linear(nonlinear(score, centers, width), *coefs)


def calibrate(name, score, labels):
    """Calibration scores only. Secondary probabilities never set the boundary."""
    if name == "shipped":
        return CUTOFF, 1., 0.
    threshold = cutoff(score[labels == 0].ravel())
    slope, bias = logistic(score.reshape(-1, 1), np.repeat(labels, score.shape[1]))
    return threshold, float(slope[0]), float(bias)


def scores(train, calibration, x, functions=readouts):
    """Stack observations for efficiency. Split back into source-major arrays."""
    cal, _ = calibration
    width = min(cal.shape[-1], x.shape[-1])
    data = np.vstack((cal[..., :width].reshape(-1, width), x[..., :width].reshape(-1, width)))
    if width < 392 or not np.isfinite(data).all():
        raise ValueError("missing forensic measurement")
    n = len(cal)*cal.shape[1]
    return {name: (s[:n].reshape(cal.shape[:2]), s[n:].reshape(x.shape[:2]))
            for name, s in functions(train, data)}


def primary(train, calibration, x):
    """Yield name, unmodified score, locked cutoff, diagnostic log odds, all arms."""
    for name, (cal, test) in scores(train, calibration, x).items():
        bound, a, b = calibrate(name, cal, calibration[1])
        yield name, test, bound, test*a+b


def boundary(reals, fraction):
    # Allow floor(fraction × n) positive decisions with conservative tie handling.
    k = int(fraction*reals.size)
    return float(np.nextafter(np.sort(reals.ravel())[::-1][k], np.inf))


def error_counts(score, y, cut):
    return dict(false_alarms=int(np.sum(score[y == 0] >= cut)), misses=int(np.sum(score[y == 1] < cut)))


def accuracy(score, y, odds, cut, reference):
    actual = np.broadcast_to(y[:, None], score.shape)
    wrong, original = (score >= cut) != actual, reference != actual
    real, fake = score[y == 0], score[y == 1]
    p = expit(odds)
    bins = np.minimum((10*p).astype(int), 9)
    binsum = np.bincount(bins.ravel(), weights=(p-actual).ravel(), minlength=10)
    proper = losses(odds, actual)
    return dict(auc=auc(fake, real), ap=float(average_precision_score(actual.ravel(), score.ravel())),
                log_loss=float(proper["log_loss"].mean()), brier=float(proper["brier"].mean()),
                ece=float(np.abs(binsum).sum()/p.size), real_scored=real.size, synthetic_scored=fake.size,
                scheduled=score.size, unresolved=0, **error_counts(score, y, cut),
                rank_tail_1pct=int(np.sum(fake >= boundary(real, .01))),
                repaired=int((original & ~wrong).sum()), broken=int((wrong & ~original).sum()))


def summary(candidates, cy, y, shipped):
    report = {}
    for name, (cal, test) in candidates.items():
        bound, a, b = calibrate(name, cal, cy)
        real = cal[cy == 0]
        targets = {} if name == "shipped" else {str(t): boundary(real, t) for t in (.005, .01, .02)}
        rows = {}
        for k, s in REGIONS.items():
            z = test[:, s]
            row = accuracy(z, y, a*z+b, bound, shipped[:, s])
            row["sensitivity"] = {t: error_counts(z, y, cutoff_t) for t, cutoff_t in targets.items()}
            rows[k] = row
        report[name] = dict(boundary=bound, diagnostic_slope=a, diagnostic_intercept=b, targets=targets,
                            real_flags_on_calibration=int(np.sum(real >= bound)), regions=rows,
                            worst_misses=max(rows[k]["misses"] for k in CONDITIONS),
                            worst_flags=max(rows[k]["false_alarms"] for k in CONDITIONS))
    return report


def contrasts(candidates, cy, y):
    results = {}
    for name, (cal, test) in candidates.items():
        bound, a, b = calibrate(name, cal, cy)
        omitted = test[:, 3:5]
        metrics = dict(cut=bound, dim_auc=auc(test[y == 1, 2], test[y == 0, 2]),
                       omitted_miss=float((omitted[y == 1] < bound).mean()),
                       omitted_fpr=float((omitted[y == 0] >= bound).mean()),
                       familiar_fpr=float((test[y == 0, :3] >= bound).mean()),
                       omitted_loss=float(np.logaddexp(0., (1-2*y[:, None])*(a*omitted+b)).mean()))
        for i, condition in enumerate(CONDITIONS):
            metrics[condition+"_miss"] = float((test[y == 1, i] < bound).mean())
            metrics[condition+"_fpr"] = float((test[y == 0, i] >= bound).mean())
        results[name] = metrics
    for other in ("scalar", "additive", "nonlinear"):
        results["token_minus_"+other] = {k: v-results[other][k] for k, v in results["token"].items()
                                         if k != "cut"}
    return results


def bootstrap(groups, candidates, draws=500):
    rng = np.random.default_rng(40561)
    (_, _), (_, cy), (_, y) = groups
    point = contrasts(candidates, cy, y)
    estimates, calibration_only = [], []
    # The middle layer is exploratory. Do not refit it or resample extra features here.
    data = [(x[..., :392], t) for x, t in groups]
    for _ in range(draws):
        train = resample(data[0], rng)
        ids, labels = resample((np.arange(len(cy)), cy), rng)
        calibration = (data[1][0][ids], labels)
        test, truth = resample(data[2], rng)
        estimates.append(contrasts(scores(train, calibration, test), labels, truth))
        changed = {k: (c[ids], z) for k, (c, z) in candidates.items()}
        calibration_only.append(contrasts(changed, labels, y))

    def intervals(arm, key, sample):
        return np.percentile([r[arm][key] for r in sample], [2.5, 97.5]).tolist()

    return {arm: {k: dict(point=v, ci95=intervals(arm, k, estimates),
                          calibration_only_ci95=intervals(arm, k, calibration_only))
                  for k, v in metrics.items()} for arm, metrics in point.items()}


def archive():
    from research.perception.check_measurements import check_transfer
    old_data()  # verify membership, digests, schedules, finite features in all three caches
    checked = check_transfer()
    reference = json.loads((ROOT / "results/phase4/transfer.json").read_text())
    for name in ("shipped", "scalar", "token"):
        rows = reference["counts"][name]
        checked[name] = dict(detections=[128-rows[k]["misses"] for k in CONDITIONS[:5]],
                             false_alarms=[rows[k]["false_alarms"] for k in CONDITIONS[:5]],
                             dim_auc=rows[CONDITIONS[2]]["auc"])
    checked["token_minus_scalar_auc"] = reference["paired"]["dim_auc_minus_scalar"]
    return checked


def main():
    from .mechanisms import diagnostics
    checked = archive()
    groups, profiles, head, receipts = load()
    train, calibration, (x, y) = groups
    candidates = scores(train, calibration, x)
    shipped = x[..., 0] >= CUTOFF
    report = dict(archive=checked, sources=receipts, arms=summary(candidates, calibration[1], y, shipped),
                  mechanisms=diagnostics(groups, profiles, head, candidates), draws=500)
    report["paired"] = bootstrap(groups, candidates)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "study.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
