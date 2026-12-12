"""Geometry and confounding diagnostics. No alternative is chosen from these outputs."""
import json

import numpy as np
from scipy.linalg import eigh, solve

from research.perception.features import CUTOFF
from research.perception.quality import cutoff
from research.perception.representations import fit
from research.perception.residual import DECILES, nonlinear, resample
from research.perception.transfer import auc
from .pixels import CONDITIONS, MIDDLE, OUT, TOKEN, load
from .study import linear, logistic, scores, summary


def unit(v):
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        raise ValueError("undefined direction")
    return v/norm


def remove(w, direction):
    u = unit(direction)
    return w - u*(w @ u)


def directions(head, w):
    """Valid changes in normalized tokens are perpendicular to 1/gamma."""
    null = unit(1/head["gamma"])
    h, v = (remove(x, null) for x in (head["w"], w))
    residual = remove(v, h)
    return h, v, residual, null


def restrict(z, y, basis):
    """Fit a restricted model without lightening the full-space ridge penalty."""
    data = z @ basis
    lhs = data.T @ data + np.eye(basis.shape[1])*.01*np.sum(z*z)
    return basis @ solve(lhs, data.T @ (y-y.mean()), assume_a="pos")


def alternatives(train, frames, head):
    x, y = train
    labels = np.repeat(y, x.shape[1])
    rows = x.reshape(len(labels), -1)
    token = rows[:, TOKEN]
    other = frames[:, TOKEN]
    weights, b = fit(token, labels)
    token_score = linear(other, weights, b)
    _, _, residual, _ = directions(head, weights)
    yield "orthogonal", linear(other-token.mean(0), residual, 0.)
    raw = rows[:, 0] - rows[:, 0].mean()
    slope = (raw @ (token @ weights + b)) / (raw @ raw)
    yield "uncorrelated_fit", token_score - slope*frames[:, 0]
    centers, width = np.quantile(rows[:, 0], DECILES), rows[:, 0].std()/4

    def controls(data):
        return np.column_stack((np.ones(len(data)), nonlinear(data[:, 0], centers, width), data[:, 1:8]))

    nuisance = np.linalg.lstsq(controls(rows), token @ weights+b, rcond=None)[0]
    yield "adjusted", token_score-linear(controls(frames), nuisance, 0.)
    mean, std = token.mean(0), token.std(0)
    z = (token - mean)/std
    beta = weights*std
    ids = np.argsort(abs(beta))[-16:]
    yield "largest16", linear((other[:, ids]-mean[ids])/std[ids], beta[ids], labels.mean())
    pc = eigh(z.T @ z, subset_by_index=(z.shape[1]-16, z.shape[1]-1))[1]
    q, _ = np.linalg.qr(np.random.default_rng(456).normal(size=(z.shape[1], 16)))
    for name, basis in (("pc16", pc), ("random16", q)):
        coef = restrict(z, labels, basis)/std
        yield name, linear(other-mean, coef, labels.mean())
    yield "isotropic", linear(other-mean, restrict(token-mean, labels, np.eye(len(mean))), labels.mean())
    middle = linear(frames[:, MIDDLE], *fit(rows[:, MIDDLE], labels))
    yield "middle", middle
    yield "combined", .5*(middle+token_score)
    for name, columns in (("quality", slice(1, 8)), ("score_grid", [0, 7])):
        yield name, linear(frames[:, columns], *logistic(rows[:, columns], labels))


def geometry(groups, head, candidates):
    (train, y), _, (test, labels) = groups
    fit_token = train[..., TOKEN].reshape(-1, 384)
    w, b = fit(fit_token, np.repeat(y, 3))
    h, v, residual, null = directions(head, w)
    standardized = w*fit_token.std(axis=0)
    sorted_energy = np.sort(unit(standardized)**2)[::-1].cumsum()
    z = (fit_token-fit_token.mean(0))/fit_token.std(0)
    eigenvalues = eigh(z.T @ z, eigvals_only=True)
    head_error, null_error = [], []
    for x, _ in groups:
        head_error.append(float(abs(linear(x[..., TOKEN], head["w"], head["b"])-x[..., 0]).max()))
        null_error.append(float(abs((x[..., TOKEN]-head["beta"]) @ null).max()))
    if max(head_error+null_error) > .002:
        raise ValueError("unexpected classification head or normalization geometry")
    halves = []
    for parity in (0, 1):
        chosen = np.concatenate([np.where(y == label)[0][parity::2] for label in (0, 1)])
        wh, bh = fit(train[chosen, :, TOKEN].reshape(-1, 384), np.repeat(y[chosen], 3))
        halves.append((remove(wh, null), linear(test[..., TOKEN], wh, bh)))
    first, second = halves
    per_condition = {}
    for i, condition in enumerate(CONDITIONS):
        ts = candidates["token"][1][:, i]
        raw = test[:, i, 0]
        ortho = test[:, i, TOKEN] @ residual
        result = {}
        for name, mask in (("all", slice(None)), ("real", labels == 0), ("synthetic", labels == 1)):
            r = np.corrcoef([s[mask] for s in (raw, ts, ortho, first[1][:, i], second[1][:, i])])
            result[name] = dict(raw_token=r[0, 1], raw_orthogonal=r[0, 2], split_half=r[3, 4])
        result["half_aucs"] = [auc(s[labels == 1, i], s[labels == 0, i]) for _, s in halves]
        per_condition[condition] = result
    return dict(head_max_abs=max(head_error), null_max_abs=max(null_error),
                cosine_full=unit(w) @ unit(head["w"]), cosine_effective=unit(v) @ unit(h),
                slope_parallel=(v @ h)/(h @ h), orthogonal_energy=(residual @ residual)/(v @ v),
                effective_half_cosine=unit(first[0]) @ unit(second[0]),
                standardized_energy_top={str(k): sorted_energy[k-1] for k in (1, 4, 16, 64)},
                standardized_pc16_variance=eigenvalues[-16:].sum()/eigenvalues.sum(),
                standardized_axes_90pct=int(np.searchsorted(sorted_energy, .9)+1),
                correlations=per_condition)


def confounding(profiles, groups):
    """Original file and alignment properties only. No displaced source labels."""
    a, _, z = profiles
    (_, labels), _, (_, test) = groups
    results = {}
    for name, cols in (("bytes", slice(1)), ("center", slice(1, 8)),
                       ("outer", slice(8, 15)), ("alignment", slice(15, None))):
        x, values = a[:, cols], z[:, cols]
        fit_ok, ok = np.isfinite(x).all(1), np.isfinite(values).all(1)
        prob = linear(values[ok], *logistic(x[fit_ok], labels[fit_ok]))
        truth = test[ok]
        results[name] = dict(fit_sources=int(fit_ok.sum()), real=int(sum(truth == 0)),
                             synthetic=int(sum(truth == 1)), auc=auc(prob[truth == 1], prob[truth == 0]))
    return results


def diagnostics(groups, profiles, head, candidates):
    train, calibration, (x, y) = groups
    extra = scores(train, calibration, x, lambda a, b: alternatives(a, b, head))
    return dict(geometry=geometry(groups, head, candidates), source_checks=confounding(profiles, groups),
                arms=summary(extra, calibration[1], y, x[..., 0] >= CUTOFF))


def auxiliary(groups, head):
    train, calibration, (x, y) = groups

    def readouts(data, frames):
        values, labels = data
        target = np.repeat(labels, values.shape[1])
        w, b = fit(values[..., TOKEN].reshape(-1, 384), target)
        yield "token", linear(frames[:, TOKEN], w, b)
        yield from alternatives(data, frames, head)

    metrics = {}
    for name, (cal, z) in scores(train, calibration, x, readouts).items():
        bound = cutoff(cal[calibration[1] == 0].ravel())
        metrics[name] = np.array([auc(z[y == 1, 2], z[y == 0, 2]),
                                  (z[y == 1, 3:5] < bound).mean()])
    changes = {k+"_minus_token": row-metrics["token"] for k, row in metrics.items() if k != "token"}
    changes["combined_minus_middle"] = metrics["combined"]-metrics["middle"]
    return changes


def main():
    groups, _, head, _ = load()
    point = auxiliary(groups, head)
    rng = np.random.default_rng(40562)
    draws = [auxiliary([resample(g, rng) for g in groups], head) for _ in range(300)]
    report = {}
    for name, delta in point.items():
        ci = np.percentile([sample[name] for sample in draws], [2.5, 97.5], axis=0)
        report[name] = {k: dict(point=delta[i], ci95=ci[:, i].tolist())
                        for i, k in enumerate(("dim_auc", "omitted_miss"))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "controls.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
