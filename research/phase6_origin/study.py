"""Frozen forensic controls under measured history imbalance. No application dependencies at run time."""
import json
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from research.perception.quality import cutoff
from research.perception.representations import fit
from research.perception.residual import nonlinear, DECILES
from research.readout.pixels import load, ROOT, TOKEN, MIDDLE, digest
from research.readout.study import linear, primary, calibrate
from research.reassessment.native import ARMS, diagnostic
from research.reassessment.forensic import inputs, probe, channel_view
from .extract import CACHE, BRANCHES, CHAINS, N, CONDITIONS, select_sources

OUT = ROOT/"results/phase6_origin"
DRAWS = 2000
REFITS = 300


def wins(d):
    return (d > 0) + .5*(d == 0)


def auc(fake, real):
    n = len(fake)
    return (rankdata(np.r_[fake, real])[:n].sum()-n*(n+1)/2)/(n*len(real))


def bounds(a):
    return np.percentile(a, [.625, 99.375], axis=0).T.tolist()


def get_scores(train, cal, x):
    raw = {}
    odds = {}
    cuts = {}
    for name, s, limit, linked in primary(train, cal, x):
        raw[name], odds[name], cuts[name] = s, linked, limit
    tx, ty = train
    w, b = fit(tx[..., MIDDLE].reshape(-1, 768), np.repeat(ty, 3))
    c = linear(cal[0][..., MIDDLE], w, b)
    s = linear(x[..., MIDDLE], w, b)
    limit, m, offset = calibrate("block6", c, cal[1])
    raw["block6"], odds["block6"], cuts["block6"] = s, s*m+offset, limit
    return raw, cuts, odds


def crossed(s, c, odds, y):
    """Rows synthetic channel, columns real channel. Sources retained for every comparison."""
    pos, neg = s[y == 1], s[y == 0]
    a = np.array([[auc(f, r) for r in neg.T] for f in pos.T])
    flags, hits = neg >= c, pos >= c
    cal = np.logaddexp(0., odds*(1-2*y[:, None])).mean(axis=0)
    pos_loss = np.logaddexp(0., -odds[y == 1]).mean(axis=0)
    neg_loss = np.logaddexp(0., odds[y == 0]).mean(axis=0)
    grid_loss = .5*(pos_loss[:, None]+neg_loss[None, :])
    np.testing.assert_allclose(grid_loss.diagonal(), cal, atol=1e-12, rtol=0)
    shifts = np.abs(s[:, 1]-s[:, 2])
    # Contrast within-source magnitude against between-label gap on dim.
    diff = np.abs(pos[:, 2, None]-neg[:, 2])
    larger = ((shifts[y == 1, None] > diff).mean()+(shifts[y == 0] > diff).mean())*.5
    return dict(auc=a.tolist(), same_channel_mean=a.diagonal().mean(), pooled=auc(pos.ravel(), neg.ravel()),
                mean_log_loss=cal.tolist(), crossed_log_loss=grid_loss.tolist(),
                detections=hits.sum(0).tolist(), flags=flags.sum(0).tolist(),
                flipped_real_vs_clean=(flags != flags[:, :1]).sum(0).tolist(),
                flipped_synthetic_vs_clean=(hits != hits[:, :1]).sum(0).tolist(),
                mixed_channel_regret=(a.diagonal().mean()-a).tolist(),
                jpeg_dim_shift_larger_than_cross_origin_dim_gap=larger)


def match(train_source, source, raw, y, width, caliper):
    """Cardinality first. A penalized edge costs more than all eligible edges combined."""
    scale = train_source.std(0)
    if np.any(scale <= 0):
        raise ValueError("constant descriptor")
    f, r = [np.flatnonzero(y == k) for k in (1, 0)]
    z = source/scale
    d = cdist(z[f], z[r], "sqeuclidean")/len(scale)
    ok = (np.abs(raw[f, None]-raw[r]) <= width) & (d <= caliper**2)
    penalty = 1+len(f)*d.max()
    i, j = linear_sum_assignment(np.where(ok, d, penalty))
    keep = ok[i, j]
    return f[i[keep]], r[j[keep]], np.sqrt(d[i[keep], j[keep]])


def source_controls(profiles, tx, ty, y, raw, rng):
    train, _, obs = [a[:, :15] for a in profiles]
    scores = {k: v[:, 2] for k, v in raw.items()}
    result = {}
    for k, size in (("bytes", 1), ("all_source_features", 15)):
        s = linear(obs[:, :size], *fit(train[:, :size], ty))
        scores[k] = s
        result[k+"_auc"] = auc(s[y == 1], s[y == 0])
    for name, limit in (("all", np.inf), ("matched", .5)):
        f, r, distance = match(train, obs, scores["scalar"], y, .01*tx[..., 0].std(), limit)
        row = result[name] = dict(n=len(f), support=len(f) >= 30)
        if not len(f):
            continue
        z = (obs[f]-obs[r])/train.std(0)
        win = {k: wins(s[f]-s[r]) for k, s in scores.items()}
        diff = win["token"]-win["nonlinear"]
        row.update(credit={k: v.mean() for k, v in win.items()}, distance=distance.mean(),
                   max_standardized_mean_gap=float(abs(z.mean(0)).max()),
                   repair=int((diff > 0).sum()), regression=int((diff < 0).sum()),
                   gain=diff.mean(), ci9875=bounds(rng.choice(diff, (DRAWS, len(diff))).mean(1)))
    return result


def positive_and_negative(y, rng):
    return np.concatenate([rng.choice(i, len(i)) for i in (np.flatnonzero(y == j) for j in (0, 1))])


def shift(s, y):
    f, r = s[y == 1], s[y == 0]
    return auc(f[:, 1], r[:, 2])-auc(f[:, 2], r[:, 1])


def refits(groups, profiles, rng):
    (tx, ty), (cx, cy), (x, y) = groups
    out = []
    for _ in range(REFITS):
        i, j, k = [positive_and_negative(a, rng) for a in (ty, cy, y)]
        logits = tx[i, :, 0].ravel()
        w, b = fit(tx[i, :, TOKEN].reshape(-1, 384), np.repeat(ty[i], 3))
        score = linear(x[k, :, TOKEN], w, b)
        c = cutoff(linear(cx[j, :, TOKEN], w, b)[cy[j] == 0].ravel())
        raw = x[k, 2, 0]
        centers, width = np.quantile(logits, DECILES), logits.std()/4
        link = fit(nonlinear(logits, centers, width), np.repeat(ty[i], 3))
        mapped = linear(nonlinear(raw, centers, width), *link)
        f, r, _ = match(profiles[0][i, :15], profiles[2][k, :15], raw, y[k], logits.std()*.01, .5)
        advantage = wins(score[f, 2]-score[r, 2])-wins(mapped[f]-mapped[r])
        out.append([len(f), advantage.mean() if len(f) else np.nan, shift(score, y[k]), c,
                    (score[y[k] == 0, 2] >= c).mean(), (score[y[k] == 1, 2] >= c).mean()])
    out = np.array(out)
    return dict(draws=len(out), matched_at_least_30=int((out[:, 0] >= 30).sum()),
                columns=["pairs", "conditional_on_nonempty_gain", "directional_shift",
                         "threshold", "dim_fpr", "dim_tpr"],
                valid=np.isfinite(out).sum(0).tolist(),
                sensitivity_ci95=np.nanpercentile(out, [2.5, 97.5], axis=0).T.tolist())


def benchmark(groups, profiles, rng):
    train, cal, (x, y) = groups
    tx, ty = train
    raw, cuts, odds = get_scores(train, cal, x)
    hist = {k: crossed(s, cuts[k], odds[k], y) for k, s in raw.items()}
    metadata = np.zeros_like(raw["scalar"])
    metadata[:, 1] = 1.
    hist["jpeg_indicator"] = crossed(metadata, .5, metadata, y)
    token = raw["token"]
    deltas = [shift(token[i], y[i]) for i in (positive_and_negative(y, rng) for _ in range(DRAWS))]
    return dict(channels=CONDITIONS, cutoffs=cuts, sources=len(y), histories=hist, unresolved=0,
                signed_shift=shift(token, y), shift_ci9875=bounds(deltas),
                quality=source_controls(profiles, tx, ty, y, raw, rng),
                sensitivity=refits(groups, profiles, rng))


def pooling(rng):
    (train, (cal, cy), (test, y)), _, _ = inputs()
    out, gains = {}, {}
    draws = [positive_and_negative(y, rng) for _ in range(DRAWS)]
    for k in ("scalar", "block6", "token"):
        c, s = probe(k, train, [cal, test])
        c, s = channel_view(c, True)[:, 2:], channel_view(s)[:, 2:]
        cuts = np.array([cutoff(v) for v in c[cy == 0].T])
        def delta(i):
            f, r = s[i[y[i] == 1]], s[i[y[i] == 0]]
            return auc(f[:, 2], r[:, 2])-auc(f[:, 3], r[:, 3])
        out[k] = dict(auc=[auc(v[y == 1], v[y == 0]) for v in s.T], cutoffs=cuts.tolist(),
                      detections=(s[y == 1] >= cuts).sum(0).tolist(), flags=(s[y == 0] >= cuts).sum(0).tolist())
        gains[k] = np.array([delta(i) for i in draws])
        out[k]["gain_ci95"] = np.percentile(gains[k], [2.5, 97.5]).tolist()
    out["token_minus_block6_gain_ci95"] = np.percentile(gains["token"]-gains["block6"], [2.5,97.5]).tolist()
    return out


def paired_compare(a, b, rng):
    d = wins(a-b)
    estimates = rng.choice(d, (DRAWS, len(d))).mean(axis=1)
    return dict(pairs=len(d), wins=int((a > b).sum()), ties=int((a == b).sum()), rate=d.mean(),
                ci9875=bounds(estimates), advantage_over_half=d.mean()-.5)


def reconstruction(groups, rng):
    names, _ = select_sources()
    with np.load(CACHE/"measurements.npz") as saved:
        x = saved["x"]
        if (str(saved["digest"]) != digest(names) or saved["branches"].tolist() != list(BRANCHES)
                or saved["chains"].tolist() != list(CHAINS) or x.shape != (N,5,3,1160)
                or not np.isfinite(x).all()):
            raise ValueError("schedule or measurement mismatch")
        result = dict(roster=digest(names), scheduled=N*15, measured=N*15, parent_counts=[N, N],
                      branches=BRANCHES, unresolved=0, median_seconds_per_15=np.median(saved["times"], axis=0).tolist(),
                      total_seconds=saved["times"].sum(0).tolist(),
                      mse_vs_original_bicubic_taesd_taef1=saved["mse"].mean(0).tolist())
    raw, cuts, odds = get_scores(*groups[:2], x.reshape(N, -1, 1160))
    result["cuts"] = cuts
    width = .01*groups[0][0][..., 0].std()
    for j, chain in enumerate(CHAINS):
        views = {k: v.reshape(N,5,3)[:, :, j] for k, v in raw.items()}
        row = result[chain] = {}
        for name, s in views.items():
            pos = s >= cuts[name]
            reference = views["shipped"] >= cuts["shipped"]
            above = np.sort(s[:, 0])[::-1]
            row[name] = dict(positive_counts=pos.sum(0).tolist(),
                             newly_positive=(pos & ~reference).sum(0).tolist(),
                             newly_negative=(~pos & reference).sum(0).tolist(),
                             above_max_real=(s > above[0]).sum(0).tolist(),
                             above_second_highest_real=(s > above[1]).sum(0).tolist(),
                             auc_vs_real=[auc(col, s[:, 0]) for col in s.T[1:]],
                             mean_scores=s.mean(0).tolist(),
                             vs_original={BRANCHES[b]: paired_compare(s[:, b], s[:, 0], rng) for b in (1,2,3)},
                             vs_bicubic={BRANCHES[b]: paired_compare(s[:, b], s[:, 1], rng) for b in (2,3)})
            # Only the real versus actual full generation row has known origin.
            l = odds[name].reshape(N, 5, 3)[:, [0, 4], j]
            row[name]["stylegan_log_loss"] = np.logaddexp(0., l*[1,-1]).mean()
        # Independent StyleGAN has no content-matched pairing. Omit that statistic.
        for b in (2,3,4):
            d = diagnostic({k: views[k][:, [0, b]] for k in ARMS}, width, 20)
            if b == 4:
                d.pop("within_parent", None)
            row[BRANCHES[b]+"_near"] = d
    return result


def main():
    start = perf_counter()
    groups, profiles, _, receipts = load()
    old = json.loads((ROOT/"results/readout/study.json").read_text())
    if old["sources"] != receipts:
        raise ValueError("changed 4F receipt")
    history = benchmark(groups, profiles, np.random.default_rng(61002))
    for k in ("shipped", *ARMS, "additive"):
        np.testing.assert_allclose(history["cutoffs"][k], old["arms"][k]["boundary"], atol=1e-10, rtol=0)
        for j, chain in enumerate(CONDITIONS):
            cell = old["arms"][k]["regions"][chain]
            np.testing.assert_allclose(history["histories"][k]["auc"][j][j], cell["auc"], atol=1e-12, rtol=0)
            assert history["histories"][k]["flags"][j] == cell["false_alarms"]
            assert history["histories"][k]["detections"][j] == 256-cell["misses"]
    print("4F parity passed", flush=True)
    out = dict(history=history, pooling=pooling(np.random.default_rng(61003)),
               matched=reconstruction(groups, np.random.default_rng(61004)))
    out["analysis_seconds"] = perf_counter()-start
    (OUT/"study.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    print(out["analysis_seconds"], "seconds")


if __name__ == "__main__":
    main()
