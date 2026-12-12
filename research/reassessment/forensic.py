"""Prospective development analysis. See docs/REASSESSMENT_FORENSIC_PLAN.md."""
import json

import numpy as np
from scipy.stats import rankdata

from research.perception.features import CACHE as OLD, CUTOFF
from research.perception.quality import cutoff
from research.perception.representations import fit
from research.perception.residual import nonlinear, DECILES
from research.readout.pixels import TOKEN, digest, load, sources
from research.readout.study import logistic
from .forensic_pixels import CACHE, OUT, LAYERS, CAL, SCHEDULE, roster

DIM, JPEG, SECOND, PIXEL = (SCHEDULE.index(k) for k in ("dim", "jpeg", "repeat", "pixels"))
PRIMARY = ("scalar", "nonlinear", "token", "block6", "dim_token")
NAMES = PRIMARY + ("block0", "block1", "block12", *("dim_"+k for k in LAYERS))
CHANNELS = ("clean", "jpeg", "dim", "repeat", "pixels", "scores")
SEED, DRAWS = 59173, 300


def inputs():
    data, _, _, locked = load()
    groups, inventory = roster()
    old = json.loads((OUT.parent/"readout/study.json").read_text())
    if any(old["sources"][key]["digest"] != row["digest"] for key, row in locked.items()):
        raise ValueError("4F roster drift")
    (x, y), (cal, cy), (initial, iy) = data
    train = dict(scalar=x[..., :1], token=x[..., TOKEN])
    keys = sources()[0]["fit"]
    for k in LAYERS:
        blocks = []
        for c in ("clean", "jpeg", "dim_capture"):
            with np.load(OLD/f"{c}.npz") as f:
                by_hash = {h: i for i, h in enumerate(f["key"][:384])}
                ix = [by_hash[h] for h in keys]
                blocks.append(f[k][ix])
        train[k] = np.stack(blocks, axis=1).astype(float)
    np.testing.assert_array_equal(train["block6"], x[..., 392:])
    result, receipt = [(train, y)], {}
    for split, names in groups.items():
        conditions = CAL if split == "calibration" else SCHEDULE
        with np.load(CACHE/f"forensic_{split}.npz") as d:
            labels = d["y"]
            np.testing.assert_array_equal(labels, [int(inventory[h]["label"]) for h in names])
            if str(d["digest"]) != digest(names) or d["schedule"].tolist() != list(conditions):
                raise ValueError("unverified input")
            arrays = {k: d[k].astype(float) for k in train}
            for k, v in arrays.items():
                if v.shape != (512, len(conditions), train[k].shape[2]) or not np.isfinite(v).all():
                    raise ValueError("incomplete extraction")
            if split == "calibration":
                np.testing.assert_array_equal(cy, labels)
                for k, ref in (("scalar", cal[..., :1]), ("token", cal[..., TOKEN]), ("block6", cal[..., 392:])):
                    np.testing.assert_allclose(arrays[k][:, :3], ref, atol=.002, rtol=0)
                    arrays[k][:, :3] = ref
            result.append((arrays, labels))
            receipt[split] = dict(digest=digest(names), sources=len(names), schedule=conditions,
                                  parity=json.loads(str(d["parity"])),
                                  batch8_ms_p50_p95_processor_model_summary=np.percentile(
                                      d["timings"], [50, 95], axis=0).tolist())
    previous = dict(scalar=initial[..., :1], token=initial[..., TOKEN])
    return result, (previous, iy), receipt


def probe(name, train, panels):
    fields, y = train
    k = name.removeprefix("dim_")
    if name == "scalar":
        return [p["scalar"][..., 0] for p in panels]
    if name == "nonlinear":
        raw = fields["scalar"].ravel()
        centers, width = np.quantile(raw, DECILES), raw.std()/4
        x = nonlinear(raw, centers, width)
        views = [nonlinear(p["scalar"][..., 0], centers, width) for p in panels]
    else:
        a = fields[k][:, 2:3] if name.startswith("dim_") else fields[k]
        x = a.reshape(-1, a.shape[-1])
        views = [p[k] for p in panels]
    w, b = fit(x, np.repeat(y, len(x)//len(y)))
    return [v @ w + b for v in views]


def close(scores, y, column, width, once=False):
    def differences(k):
        a = scores[k][:, column]
        return a[y == 1, None]-a[y == 0]
    gap = np.abs(differences("scalar"))
    i, j = np.nonzero(gap <= width)
    if once:
        used_i, used_j, keep = set(), set(), []
        for pos in np.argsort(gap[i, j], kind="stable"):
            if i[pos] not in used_i and j[pos] not in used_j:
                keep.append(pos)
                used_i.add(i[pos])
                used_j.add(j[pos])
        i, j = i[keep], j[keep]
    if not len(i):
        raise ValueError("no close pairs")
    stats = dict(width=width, pairs=len(i), synthetic=len(set(i)), real=len(set(j)))
    for k in ("scalar", "nonlinear", "token"):
        d = differences(k)[i, j]
        stats[k] = ((d > 0)+.5*(d == 0)).mean()
    stats["gain"] = stats["token"]-stats["nonlinear"]
    return stats


def order(s, y):
    n = (y == 1).sum()
    return (rankdata(s, axis=0)[y == 1].sum(axis=0)-n*(n+1)/2)/(n*(len(y)-n))


def contrasts(aucs):
    cube = aucs[:8].reshape(2, 2, 2)
    effects = {}
    for axis, k in enumerate(("gain", "blur", "noise")):
        effects[k] = np.diff(cube, axis=axis).mean()
    for i, j, k in ((0, 1, "gain_blur"), (0, 2, "gain_noise"), (1, 2, "blur_noise")):
        effects[k] = np.diff(np.diff(cube, axis=i), axis=j).mean()
    effects["triple"] = np.diff(np.diff(np.diff(cube, axis=0), axis=1), axis=2).item()
    return effects


def channel_view(s, calibration=False):
    a = s if calibration else s[:, [0, JPEG, DIM, SECOND, PIXEL]]
    return np.column_stack((a, (a[:, 2]+a[:, 3])*.5))


def score(groups, detail=False):
    train, (cal, cy), (fresh, y) = groups
    points, report, measured = {}, {}, {}
    for k in NAMES if detail else PRIMARY:
        c, s = probe(k, train, [cal, fresh])
        measured[k] = s
        pooled = cutoff(c[cy == 0, :3].ravel())
        aucs = order(s, y)
        if k in PRIMARY:
            points[k+".dim_auc"] = aucs[DIM]
        if k in ("scalar", "token"):
            points.update({k+".effect."+a: v for a, v in contrasts(aucs).items()})
            for col in (JPEG, DIM):
                points[k+"."+SCHEDULE[col]+"_minus_clean"] = aucs[col]-aucs[0]
        aligned_c, aligned = channel_view(c, True), channel_view(s)
        areas = order(aligned, y)
        summary = {}
        for col, name in enumerate(CHANNELS):
            raw, z = aligned_c[:, col], aligned[:, col]
            threshold = cutoff(raw[cy == 0])
            tp = (z[y == 1] >= threshold).sum()
            fp = (z[y == 0] >= threshold).sum()
            global_tp = (z[y == 1] >= pooled).sum()
            if k in ("scalar", "token"):
                points[k+"."+name+".auc"] = areas[col]
                points[k+"."+name+".boundary_gain"] = (tp-global_tp)/(y == 1).sum()
                points[k+"."+name+".local_fpr"] = fp/(y == 0).sum()
                points[k+"."+name+".local_tpr"] = tp/(y == 1).sum()
            if detail:
                a, b = logistic(raw[:, None], cy)
                odds = z*a[0]+b
                summary[name] = dict(auc=areas[col], local_cut=threshold, detections=int(tp), flags=int(fp),
                                     pooled_detections=int(global_tp), pooled_flags=int((z[y == 0] >= pooled).sum()),
                                     local_log_loss=np.logaddexp(0, (1-2*y)*odds).mean())
        if detail:
            report[k] = dict(pooled=pooled, channels=summary)
            if k in ("scalar", "token"):
                report[k].update(factorial=distribution(s, y, pooled, aucs),
                                 repeated=repeat_diagnostics(aligned, y, summary))
    for k in ("scalar", "nonlinear", "block6", "dim_token"):
        points["token_minus_"+k] = points["token.dim_auc"]-points[k+".dim_auc"]
    for arm, controls in (("scores", ("dim", "repeat")), ("pixels", ("dim", "repeat", "scores"))):
        for control in controls:
            for metric in ("auc", "local_tpr", "local_fpr"):
                points[arm+"_minus_"+control+"."+metric] = points[f"token.{arm}.{metric}"]-points[f"token.{control}.{metric}"]
    width = .01*train[0]["scalar"].std()
    near = close(measured, y, DIM, width)
    for k in ("token", "nonlinear", "scalar", "gain"):
        points["near."+k] = near[k]
    if detail:
        report["close"] = dict(primary=near, narrow=close(measured, y, DIM, width/2),
                               wide=close(measured, y, DIM, 2*width), unique=close(measured, y, DIM, width, True),
                               repeat=close(measured, y, SECOND, width))
        report["shipped"] = distribution(measured["scalar"], y, CUTOFF, order(measured["scalar"], y))
        report["geometry"] = {k: geometry(fresh[k], y) for k in ("token", *LAYERS)}
    return points, report


def distribution(scores, y, threshold, aucs):
    rows = {}
    for j, key in enumerate(SCHEDULE):
        z = scores[:, j]
        r, f = z[y == 0], z[y == 1]
        means = [r.mean(), f.mean()]
        rows[key] = dict(auc=aucs[j], real_flag=int((r >= threshold).sum()), detected=int((f >= threshold).sum()),
                         mean=means, sd=[r.std(), f.std()], gap=means[1]-means[0], midpoint=np.mean(means))
    return rows


def repeat_diagnostics(s, y, summary):
    first, second = s[:, 2], s[:, 3]
    np.testing.assert_array_equal((first+first)*.5, first)
    result = {}
    for label, name in enumerate(("real", "synthetic")):
        i = y == label
        e1 = (first[i] >= summary["dim"]["local_cut"]) != label
        e2 = (second[i] >= summary["repeat"]["local_cut"]) != label
        result[name] = dict(correlation=np.corrcoef(first[i], second[i])[0, 1],
                            rms_change=np.sqrt(np.mean((first[i]-second[i])**2)),
                            error_both=int((e1 & e2).sum()), first_only=int((e1 & ~e2).sum()),
                            second_only=int((e2 & ~e1).sum()))
    return result


def geometry(x, y):
    # ANOVA of paired displacement in the measured coordinates, equal class sizes.
    def energy(a):
        return (a*a).sum(-1).mean()
    result = {}
    for j, k in enumerate(SCHEDULE[1:], 1):
        delta = x[:, j]-x[:, 0]
        centers = np.stack([delta[y == label].mean(0) for label in (0, 1)])
        common = delta.mean(0)
        parts = dict(shared=energy(common), differential=energy(centers-common),
                     residual=energy(delta-centers[y]))
        np.testing.assert_allclose(sum(parts.values()), energy(delta))
        result[k] = dict(total=energy(delta), **parts)
    return result


def draw(group, rng, primary):
    arrays, y = group
    indexes = [np.flatnonzero(y == c) for c in (0, 1)]
    ix = np.concatenate([rng.choice(i, len(i)) for i in indexes])
    return {k: arrays[k][ix] for k in primary}, y[ix]


def main():
    groups, (old, iy), receipt = inputs()
    train = groups[0]
    historic = {k: probe(k, train, [old])[0] for k in PRIMARY[:3]}
    previous = close(historic, iy, 2, .01*train[0]["scalar"].std())
    expected = json.loads((OUT.parent/"readout/independent.json").read_text())["exploratory_close_dim_pairs"]
    for k in ("pairs", "synthetic", "real", "width", "token", "nonlinear", "scalar", "gain"):
        ref = expected[k] if k in expected else expected["near_"+k]["point"]
        np.testing.assert_allclose(previous[k], ref, atol=1e-12, rtol=0)
    points, report = score(groups, True)
    rng = np.random.default_rng(SEED)
    samples = []
    for i in range(DRAWS):
        sample = [draw(group, rng, ("scalar", "token", "block6")) for group in groups]
        samples.append(score(sample)[0])
        if (i+1) % 50 == 0:
            print(i+1, flush=True)
    intervals = {k: dict(point=p, ci95=np.percentile([r[k] for r in samples], [2.5, 97.5]).tolist())
                 for k, p in points.items()}
    payload = dict(previous=previous, receipt=receipt, complete_draws=len(samples), intervals=intervals, **report)
    (OUT/"forensic.json").write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
