"""Reconstruct the original paired development panel without relying on its summary tables."""
from collections import defaultdict
import json
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr

from .features import CUTOFF, OUTPUT, records, CONDITIONS


def panel():
    by_condition = defaultdict(dict)
    for row in records("results/robustness/paired.csv"):
        if row["panel"] != "comparison":
            continue
        condition = row["family"], int(row["severity"])
        source = row["source_sha256"]
        if source in by_condition[condition]:
            raise ValueError("repeated source within condition")
        by_condition[condition][source] = row
    clean = by_condition["clean", 0]
    keys = sorted(clean, key=lambda key: (clean[key]["label"], key))
    if len(by_condition) != 46:
        raise ValueError("incomplete condition schedule")
    for rows in by_condition.values():
        if rows.keys() != clean.keys() or [rows[k]["label"] for k in keys] != ["0"]*64+["1"]*64:
            raise ValueError("inconsistent paired observations")
    return keys, by_condition


def auc_matrix(real, fake):
    """One unit of weight per positive-negative pair. Ties receive half credit."""
    return (fake[:, None] > real) + .5*(fake[:, None] == real)


def bootstrap_weights(seed=408):
    rng = np.random.default_rng(seed)
    return rng.multinomial(64, np.full(64, 1/64), (2, 2000))


def interval(values):
    return np.percentile(values, [2.5, 97.5]).tolist()


def sample_auc(matrix, weights):
    return np.einsum("ij,ij->i", weights[1] @ matrix, weights[0]) / 64**2


def summarize(scores, clean, weights):
    real, fake = scores
    rank = auc_matrix(real, fake)
    relative = np.array([v-clean[i] for i, v in enumerate(scores)])
    result = {"auc": float(rank.mean()), "auc_ci": interval(sample_auc(rank, weights)),
              "above_max_real": int((fake > real.max()).sum()),
              "above_max_clean_real": int((fake > clean[0].max()).sum())}
    for i, name in enumerate(("real", "synthetic")):
        changed = scores[i]
        flags = changed >= CUTOFF
        correct = flags == i
        prior = (clean[i] >= CUTOFF) == i
        result[name] = dict(
            flagged=int(flags.sum()), n=len(flags), repaired=int((correct & ~prior).sum()),
            broken=int((~correct & prior).sum()), quantiles=np.percentile(changed, [10, 50, 90]).tolist(),
            median_shift=float(np.median(relative[i])),
            rho=float(spearmanr(clean[i], changed).statistic),
            mean_change_ci=interval(weights[i] @ relative[i] / 64),
            mean_change=float(relative[i].mean()),
            raw_brier=float(((expit(changed)-i)**2).mean()),
            raw_log_loss=float(np.logaddexp(0, (1-2*i)*changed).mean()))
    return result


def analyze():
    keys, grouped = panel()
    weights = bootstrap_weights()
    arrays = {cond: np.array([float(rows[k]["community_logit"]) for k in keys]).reshape(2, 64)
              for cond, rows in grouped.items()}
    clean = arrays["clean", 0]
    output = {}
    matrix = np.zeros((len(arrays), len(arrays)))
    mixture = np.zeros((64, 64))
    matched = np.zeros_like(mixture)
    for i, (_, fake) in enumerate(arrays.values()):
        for j, (real, _) in enumerate(arrays.values()):
            pair = auc_matrix(real, fake)
            matrix[i, j] = pair.mean()
            mixture += pair / matrix.size
            if i == j:
                matched += pair / len(matrix)
    for cond, scores in arrays.items():
        output["/".join(map(str, cond))] = summarize(scores, clean, weights)
    comparisons = {}
    for family, level in CONDITIONS[1:]:
        real, fake = arrays[family, level]
        paired = auc_matrix(real, fake)
        cross = auc_matrix(clean[0], fake)
        drop = paired - auc_matrix(*clean)
        comparisons[family] = dict(
            within_minus_clean=float(drop.mean()), ci=interval(sample_auc(drop, weights)),
            versus_clean_real=float(cross.mean()), versus_clean_real_ci=interval(sample_auc(cross, weights)),
            discordant_with_clean=int((drop != 0).sum()))
    return dict(conditions=output, focal=comparisons, within_mean=float(matched.mean()),
                mixture=float(mixture.mean()), mixture_ci=interval(sample_auc(mixture, weights)),
                mixture_minus_within_ci=interval(sample_auc(mixture-matched, weights)),
                order=list(output), synthetic_rows_real_columns=matrix.tolist())


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = analyze()
    (OUTPUT / "distributions.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
