"""Frozen full-coverage readout comparison. Keep acquisition membership out of the features."""
import json
from time import perf_counter_ns

import numpy as np
from scipy.stats import rankdata

from research.reasoning.dependence import fit_score
from .features import CACHE, OUTPUT, CUTOFF
from .quality import cutoff
from .representations import fit
from .transfer_pixels import SCHEDULE, populations


def load():
    from hashlib import sha256
    samples, inventory = populations()
    pools = []
    for split, names in samples.items():
        with np.load(CACHE / f"readout_{split}.npz") as saved:
            x, y = saved["x"], saved["y"]
            if (str(saved["digest"]) != sha256("".join(names).encode()).hexdigest() or
                    not np.array_equal(saved["y"], [int(inventory[k]["label"]) for k in names]) or
                    saved["schedule"].tolist() != list(SCHEDULE if split == "transfer" else SCHEDULE[:3]) or
                    not np.isfinite(x).all()):
                raise ValueError("measurements outside frozen populations")
            pools.append((x, y))
    return pools


def decision_scores(fitting, calibration, assessment):
    x, y = fitting
    x = x.reshape(-1, x.shape[-1])
    y = np.repeat(y, fitting[0].shape[1])
    cal = calibration[0][calibration[1] == 0]
    test = assessment[0]
    yield "shipped", test[..., 0], CUTOFF
    yield "scalar", test[..., 0], cutoff(cal[..., 0].ravel())
    for name, selection in (("additive", slice(8)), ("quality_ridge", slice(8)), ("token", slice(8, None))):
        if name == "additive":
            _, params = fit_score(x[:, selection], y, x[:, selection])
            weight, bias = params["weights"], params["intercept"]
        else:
            weight, bias = fit(x[:, selection], y)
        # Identical summation for single examples and batched calls.
        limit = cutoff((np.sum(cal[..., selection]*weight, axis=-1)+bias).ravel())
        yield name, np.sum(test[..., selection]*weight, axis=-1)+bias, limit


def auc(positive, negative):
    p, q = positive.size, negative.size
    ranks = rankdata(np.r_[positive.ravel(), negative.ravel()])[:p]
    return float((ranks.sum()-p*(p+1)/2)/(p*q))


def counts(values, labels, threshold, shipped):
    decision = values >= threshold
    actual = np.broadcast_to(labels[:, None], values.shape)
    wrong, old_wrong = decision != actual, shipped != actual
    return dict(auc=auc(values[labels == 1], values[labels == 0]),
                per_class=int(values.size//2), false_alarms=int(decision[labels == 0].sum()),
                misses=int((~decision[labels == 1]).sum()),
                repaired=int((old_wrong & ~wrong).sum()), broken=int((wrong & ~old_wrong).sum()))


def contrasts(groups):
    y = groups[-1][1]
    metrics = {}
    for name, z, cut in decision_scores(*groups):
        metrics[name] = dict(dim_auc=auc(z[y == 1, 2], z[y == 0, 2]),
                             unseen_miss=float((z[y == 1, 3:] < cut).mean()),
                             unseen_fpr=float((z[y == 0, 3:] >= cut).mean()),
                             familiar_fpr=float((z[y == 0, :3] >= cut).mean()))
    result = dict(metrics["token"])
    for comparator in ("scalar", "additive", "quality_ridge"):
        for metric in ("dim_auc", "unseen_miss", "unseen_fpr"):
            result[metric+"_minus_"+comparator] = metrics["token"][metric] - metrics[comparator][metric]
    return result


def refit(groups, draws=300):
    rng = np.random.default_rng(482)
    point = contrasts(groups)
    changes = []
    for _ in range(draws):
        sample = []
        for x, y in groups:
            classes = [np.flatnonzero(y == i) for i in (0, 1)]
            chosen = np.concatenate([rng.choice(ix, len(ix)) for ix in classes])
            sample.append((x[chosen], y[chosen]))
        changes.append(contrasts(sample))
    return {k: dict(point=value, ci95=np.percentile([d[k] for d in changes], [2.5, 97.5]).tolist())
            for k, value in point.items()}


def main():
    groups = load()
    x, y = groups[-1]
    comparison = {}
    regions = {"familiar": slice(3), "omitted": slice(3, None)}
    regions.update({k: slice(i, i+1) for i, k in enumerate(SCHEDULE)})
    for name, z, cut in decision_scores(*groups):
        comparison[name] = {k: counts(z[:, i], y, cut, x[:, i, 0] >= CUTOFF) for k, i in regions.items()}
    reference, label = groups[0]
    w, b = fit(reference[..., 8:].reshape(-1, 384), np.repeat(label, 3))
    costs = []
    for row in x[..., 8:].reshape(-1, 384):
        t = perf_counter_ns()
        np.sum(row*w)+b
        costs.append((perf_counter_ns()-t)/1000)
    report = dict(counts=comparison, paired=refit(groups), numeric_bytes=w.nbytes+16,
                  token_read_us_p50_p95=np.percentile(costs, [50, 95]).tolist())
    (OUTPUT / "transfer.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
