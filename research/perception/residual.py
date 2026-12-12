"""Retrospective scalar-remapping control on the frozen second development sample."""
import json

import numpy as np

from .features import OUTPUT
from .representations import fit
from .transfer import SCHEDULE, load


DECILES = np.arange(1, 10)/10


def nonlinear(score, centers, width):
    radius = (score[..., None] - centers)/width
    return np.concatenate([score[..., None], np.exp(-.5*radius**2)], axis=-1)


def predictions(train, test):
    features, y = train
    rows = features.reshape(-1, features.shape[-1])
    labels = np.repeat(y, features.shape[1])
    centers = np.quantile(rows[:, 0], DECILES)
    width = rows[:, 0].std()/4
    raw = test[..., 0]
    weights, bias = fit(nonlinear(rows[:, 0], centers, width), labels)
    mapped = nonlinear(raw, centers, width) @ weights + bias
    weights, bias = fit(rows[:, 8:], labels)
    token = np.sum(test[..., 8:]*weights, axis=-1) + bias
    return np.stack([raw, mapped, token], axis=-1)


def compare(scores, labels, boundaries):
    """Weights are pairs, within one condition. Preserve all ties and empty bins."""
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    pos_bin = np.searchsorted(boundaries, positives[:, 0], side="right")
    neg_bin = np.searchsorted(boundaries, negatives[:, 0], side="right")
    shared = pos_bin[:, None] == neg_bin[None, :]
    diff = positives[:, None, :] - negatives
    credits = (diff > 0) + .5*(diff == 0)
    result = dict(pairs=int(shared.sum()), positive_sources=int(shared.any(axis=1).sum()),
                  negative_sources=int(shared.any(axis=0).sum()))
    for name, block in (("all", credits), ("same_bin", credits[shared])):
        if not block.size:
            result[name] = None
            continue
        raw, mapped, token = block.reshape(-1, 3).mean(axis=0)
        result[name] = dict(raw=raw, nonlinear=mapped, token=token, token_minus_raw=token-raw,
                            token_minus_nonlinear=token-mapped)
    return result


def assess(groups):
    train, (calibration, _), (test, label) = groups
    boundaries = np.quantile(calibration[..., 0], DECILES)
    scores = predictions(train, test)
    return {name: compare(scores[:, i], label, boundaries)
            for i, name in enumerate(SCHEDULE) if i >= 2}


def resample(group, rng):
    x, y = group
    parts = [np.flatnonzero(y == c) for c in (0, 1)]
    idx = np.concatenate([rng.choice(part, len(part)) for part in parts])
    return x[idx], y[idx]


def main():
    groups = load()
    result = assess(groups)
    rng = np.random.default_rng(486)
    draws = [assess([resample(group, rng) for group in groups]) for _ in range(300)]
    for condition, row in result.items():
        for name in ("all", "same_bin"):
            valid = [draw[condition][name] for draw in draws if draw[condition][name] is not None]
            row[name+"_valid_draws"] = len(valid)
            if valid and row[name]:
                row[name+"_ci95"] = {k: np.percentile([r[k] for r in valid], [2.5, 97.5]).tolist()
                                     for k in row[name]}
    (OUTPUT / "residual.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
