"""Recheck the 4A and 4D aggregates using only recorded development measurements."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .quality_audit import newton_fit


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/phase4"
LOCAL = ROOT / ".runtime/phase4"
FAMILIES = ("clean", "jpeg", "dim_capture", "message_copy")


def verify(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)


def rank_auc(real, fake):
    n = len(fake)
    ranks = rankdata(np.concatenate((real, fake)))
    return (ranks[-n:].sum() - n*(n+1)/2) / (len(real)*n)


def check_archive():
    saved = json.loads((RESULTS / "distributions.json").read_text())
    rows = {}
    with (ROOT / "results/robustness/paired.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["panel"] == "comparison":
                key = (row["family"] + "/" + row["severity"], row["source_sha256"])
                if key in rows:
                    raise ValueError("duplicate observation")
                rows[key] = int(row["label"]), float(row["community_logit"])
    labels = {h: label for (condition, h), (label, _) in rows.items() if condition == "clean/0"}
    order = sorted(labels, key=lambda h: (labels[h], h))
    verify([labels[h] for h in order], [0]*64 + [1]*64)
    verify(len(rows), 46*128)
    scores = []
    for name in saved["order"]:
        verify([rows[name, h][0] for h in order], [labels[h] for h in order])
        values = np.array([rows[name, h][1] for h in order])
        stats = saved["conditions"][name]
        real, fake = values.reshape(2, 64)
        verify((fake > max(real)).sum(), stats["above_max_real"])
        verify((fake > max(rows["clean/0", h][1] for h in order[:64])).sum(),
               stats["above_max_clean_real"])
        for key, subset in (("real", real), ("synthetic", fake)):
            verify((subset >= 5.499437332153321).sum(), stats[key]["flagged"])
        verify(rank_auc(real, fake), stats["auc"])
        scores.append(values)
    real, fake = np.split(np.asarray(scores), 2, axis=1)
    grid = [[rank_auc(r, f) for r in real] for f in fake]
    verify(grid, saved["synthetic_rows_real_columns"])
    verify(rank_auc(real.ravel(), fake.ravel()), saved["mixture"])
    verify(np.trace(grid) / len(scores), saved["within_mean"])
    return order, dict(sources=len(order), observations=len(rows), rank_auc_cells=np.size(grid))


def fit_token(inputs, y, test, index):
    # Rows within a source are adjacent in this reimplementation.
    x = inputs[index].reshape(-1, inputs.shape[-1])
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    ridge = Ridge(alpha=.01 * np.sum(z*z), solver="cholesky")
    ridge.fit(z, np.repeat(y[index], inputs.shape[1]))
    return ridge.predict(scaler.transform(test))


def alignment(x, y):
    # Closed-form off-diagonal HSIC. Its common normalizer cancels in the ratio.
    def inner(a, b):
        n = len(a)
        return (np.sum(a*b) - 2*a.sum(0).dot(b.sum(0))/(n-2)
                + a.sum()*b.sum()/((n-1)*(n-2)))

    a, b = x @ x.T, y @ y.T
    np.fill_diagonal(a, 0)
    np.fill_diagonal(b, 0)
    return inner(a, b)/np.sqrt(inner(a, a)*inner(b, b))


def check_token(order):
    saved = json.loads((RESULTS / "representations.json").read_text())
    vectors, targets, logits, clean = [], {}, {}, {}
    alignments = 0
    for name in FAMILIES:
        with np.load(LOCAL / "features" / f"{name}.npz") as data:
            if list(data["key"][-128:]) != order:
                raise ValueError("unexpected source order")
            targets[name] = data["cls"][-128:].astype(float)
            logits[name] = data["logit"][-128:].ravel()
            for key in ("block0", "block1", "block6", "block12", "cls", "logit"):
                tap = data[key][-128:].astype(float)
                if name == "clean":
                    clean[key] = tap
                for field, part in (("cka", slice(None)), ("real_cka", slice(64)), ("fake_cka", slice(64, None))):
                    verify(alignment(clean[key][part], tap[part]), saved["scores"][key][name][field])
                    alignments += 1
            if name == "clean":
                roster = data["key"][:384].tolist()
                labels = data["label"][:384]
                if len(set(roster + order)) != 512:
                    raise ValueError("unpaired fit and assessment populations")
            if name != "message_copy":
                if list(data["key"][:-128]) != roster:
                    raise ValueError("unpaired fit schedule")
                verify(data["label"][:-128], labels)
                vectors.append(data["cls"][:-128].astype(float))
    verify(labels, [0]*192 + [1]*192)
    x = np.stack(vectors, axis=1)
    predictions = fit_token(x, labels, np.vstack(list(targets.values())), np.arange(384))
    result = {}
    for name, scores in zip(FAMILIES, predictions.reshape(4, 128), strict=True):
        token_auc = rank_auc(scores[:64], scores[64:])
        verify(token_auc, saved["scores"]["cls"][name]["mixed_fit"]["auc"])
        # Compare positive-negative pair reversals, retaining both directions.
        original = logits[name]
        old = original[64:, None] > original[:64]
        new = scores[64:, None] > scores[:64]
        result[name] = dict(auc=float(token_auc), pairs_repaired=int((~old & new).sum()),
                            pairs_broken=int((old & ~new).sum()))
    rng = np.random.default_rng(409)
    draws = []
    for _ in range(300):
        fit_index = np.r_[rng.integers(192, size=192), rng.integers(192, 384, size=192)]
        token = fit_token(x, labels, targets["dim_capture"], fit_index)
        fake = rng.integers(64, size=64) + 64
        real = rng.integers(64, size=64)
        raw = logits["dim_capture"]
        auc = rank_auc(token[real], token[fake])
        draws.append((auc, auc-rank_auc(raw[real], raw[fake])))
    bounds = np.quantile(draws, [.025, .975], axis=0).T
    verify(bounds[0], saved["primary"]["dim_cls_auc_ci"])
    verify(bounds[1], saved["primary"]["delta_vs_raw_ci"])
    return roster, dict(mixed_fit=result, alignments=alignments, refits=len(draws), dim_auc_ci=bounds[0].tolist(),
                        delta_ci=bounds[1].tolist())


def decisions(y, kept, flagged):
    return dict(real_scored=int(kept[y == 0].sum()), fake_scored=int(kept[y == 1].sum()),
                false_alarms=int((kept & flagged)[y == 0].sum()),
                misses=int((kept & ~flagged)[y == 1].sum()))


def check_selective(x, y, reference, rules):
    result, selected, flags = {}, {}, {}
    for arm, base in (("C", "B"), ("E", "D")):
        rule = rules[arm]
        weights = np.asarray(rule["weights"])
        # Individual rows must reproduce the exact empirical boundary in calibration.
        scores = [np.sum(row[:len(weights)] * weights) + rule["intercept"]
                  for row in x.reshape(-1, x.shape[-1])]
        s = np.asarray(scores).reshape(x.shape[:2])
        center = rules[base]["cutoff"]
        low = center - rule["minimum"]
        high = center + rule["minimum"]
        keep = (s <= low) | (s >= high)
        flag = s >= rule["cutoff"]
        for key, count in decisions(y, keep, flag).items():
            verify(count, reference[arm][key])
        rank = rankdata(abs(s-center), method="ordinal").reshape(s.shape)
        matched = rank > s.size // 10
        for key, count in decisions(y, matched, flag).items():
            verify(count, reference[arm]["matched"][key])
        # Post-primary control. Keep the exact same selected observations, change
        # only the classification boundary back to the center of the excluded band.
        frozen = decisions(y, keep, s >= center)
        switched = keep & flag & (s < center)
        result[arm] = dict(with_original_boundary=frozen,
                           matched_with_original_boundary=decisions(y, matched, s >= center),
                           extra_real_flags=int(switched[y == 0].sum()),
                           extra_synthetic_flags=int(switched[y == 1].sum()))
        selected[arm], flags[arm] = keep, flag
    common = selected["C"] & selected["E"]
    result["common_support"] = {arm: decisions(y, common, flag) for arm, flag in flags.items()}
    # Diagnostic conditional on frozen rules. Resample each source with all renditions.
    rng = np.random.default_rng(411)
    for label, name in enumerate(("fpr", "fnr")):
        mask = common[y == label]
        c_wrong = (flags["C"][y == label] != label) & mask
        e_wrong = (flags["E"][y == label] != label) & mask
        ids = rng.integers(len(mask), size=(2000, len(mask)))
        delta = e_wrong.sum(1)-c_wrong.sum(1)
        error_change = delta[ids].sum(1) / mask.sum(1)[ids].sum(1)
        result["common_support"][name+"_E_minus_C"] = dict(
            delta=float(delta.sum()/mask.sum()), ci=np.quantile(error_change, [.025, .975]).tolist(),
            repairs=int((c_wrong & ~e_wrong).sum()), breaks=int((e_wrong & ~c_wrong).sum()))
    return result


def check_quality(order, roster):
    saved = json.loads((RESULTS / "quality.json").read_text())
    for name, ids in (("historical", order), ("fit", roster)):
        digest = sha256("".join(sorted(ids)).encode()).hexdigest()
        if digest != saved["inputs"][name]["panel_digest"]:
            raise ValueError("source population differs between studies")
    result = {}
    with np.load(LOCAL / "quality/measurements.npz") as data:
        for name, split, key, columns in (
                ("calibration", "calibration", None, slice(None)),
                ("historical", "historical", "pooled", slice(None)),
                ("familiar", "fresh", "familiar", slice(0, 3)),
                ("transfer", "fresh", "transfer", slice(3, 6))):
            reference = saved[split] if key is None else saved[split][key]
            result[name] = check_selective(data[split][:, columns], data[split+"_label"],
                                           reference, saved["rules"])
    return result


def transfer_arms(fit, calibration, test):
    x, truth = fit
    cal, cal_label = calibration
    probe, _ = test
    # Score all frames in a single array, splitting after inference. The real
    # labels are only used to choose the prescribed calibration quantile.
    real = cal[cal_label == 0].reshape(-1, cal.shape[2])
    examples = np.vstack((real, probe.reshape(-1, probe.shape[2])))
    coeff, bias = newton_fit(x[..., :8], truth)
    all_scores = {"scalar": examples[:, 0], "additive": examples[:, :8] @ coeff + bias}
    for arm, cols in (("quality_ridge", slice(8)), ("token", slice(8, None))):
        all_scores[arm] = fit_token(x[..., cols], truth, examples[:, cols], np.arange(len(x)))
    for arm, values in all_scores.items():
        # A strict comparison to the order statistic is equivalent to >= nextafter.
        rank = len(real)-1-len(real)//100
        limit = np.partition(values[:len(real)], rank)[rank]
        observed = values[len(real):].reshape(probe.shape[:2])
        yield arm, observed, observed > limit
    yield "shipped", probe[..., 0], probe[..., 0] >= 5.499437332153321


def recheck_transfer(groups, reference=None):
    y = groups[-1][1]
    truth = y[:, None]
    baseline = groups[-1][0][..., 0] >= 5.499437332153321
    metrics = {}
    for arm, values, flags in transfer_arms(*groups):
        real, fake = values[y == 0], values[y == 1]
        metrics[arm] = dict(dim_auc=rank_auc(real[:, 2], fake[:, 2]),
                            unseen_miss=float((~flags[y == 1, 3:]).mean()),
                            unseen_fpr=float(flags[y == 0, 3:].mean()),
                            familiar_fpr=float(flags[y == 0, :3].mean()))
        if reference:
            for name, index in reference["regions"].items():
                old, new = baseline[:, index] != truth, flags[:, index] != truth
                expected = reference["counts"][arm][name]
                verify((old & ~new).sum(), expected["repaired"])
                verify((new & ~old).sum(), expected["broken"])
                verify(new[y == 0].sum(), expected["false_alarms"])
                verify(new[y == 1].sum(), expected["misses"])
                verify(rank_auc(real[:, index].ravel(), fake[:, index].ravel()), expected["auc"])
    result = dict(metrics["token"])
    for control in ("scalar", "quality_ridge", "additive"):
        for key in ("dim_auc", "unseen_miss", "unseen_fpr"):
            result[f"{key}_minus_{control}"] = metrics["token"][key] - metrics[control][key]
    return result


def check_transfer():
    saved = json.loads((RESULTS / "transfer.json").read_text())
    groups = []
    for key in ("fit", "calibration", "transfer"):
        with np.load(LOCAL / "features" / f"readout_{key}.npz") as data:
            groups.append((data["x"], data["y"]))
            schedule = data["schedule"].tolist()
    saved["regions"] = {"familiar": slice(3), "omitted": slice(3, None)}
    saved["regions"].update({name: [i] for i, name in enumerate(schedule)})
    point = recheck_transfer(groups, saved)
    rng = np.random.default_rng(482)
    draws = []
    for _ in range(300):
        resampled = []
        for x, y in groups:
            indices = np.concatenate([rng.choice(np.where(y == label)[0], (y == label).sum())
                                      for label in (0, 1)])
            resampled.append((x[indices], y[indices]))
        draws.append(recheck_transfer(resampled))
    for key, expected in saved["paired"].items():
        verify(point[key], expected["point"])
        verify(np.quantile([r[key] for r in draws], [.025, .975]), expected["ci95"])
    return dict(arm_population_comparisons=len(saved["counts"])*len(saved["regions"]),
                primary_and_secondary_intervals=len(point), refits=len(draws))


def main():
    order, counts = check_archive()
    fit, token = check_token(order)
    output = dict(archive=counts, token=token, selective=check_quality(order, fit))
    output["transfer"] = check_transfer()
    (RESULTS / "check-measurements.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
