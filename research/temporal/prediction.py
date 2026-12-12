"""Forecast future detector measurements from a bounded, within-visit history."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np


METHODS = ("persistence", "velocity", "trend", "acceleration")
HORIZONS = (1, 3, 6)
POLICIES = ("none", "uniform", "latest", "quality", "surprise")
TARGETS = ("yaw", "points")
PRIVATE = Path(".runtime/phase2/prediction")
PUBLIC = Path("results/phase2/prediction.json")


@lru_cache(maxsize=128)
def _weights(method, positions, target):
    """Linear weights for the available rows relative to the last scheduled slot."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method}")
    n = len(positions)
    w = np.zeros(n)
    if n < METHODS.index(method) + 1:
        return np.full(n, np.nan)
    if method == "persistence":
        w[-1] = 1.
    elif method == "velocity":
        k = (target - positions[-1]) / (positions[-1] - positions[-2])
        w[-2:] = (-k, 1. + k)
    else:
        degree = 1 if method == "trend" else 2
        design = np.vander(positions, degree + 1, increasing=True)
        w = np.power(float(target), np.arange(degree + 1)) @ np.linalg.pinv(design)
    return w


def forecast(history, horizon, method="velocity"):
    """Predict a scalar or vector at horizon scheduled ticks beyond the last row."""
    if horizon <= 0 or int(horizon) != horizon:
        raise ValueError("horizon must be a positive integer")
    history = np.asarray(history, dtype=float)[-4:]
    if history.ndim < 1:
        raise ValueError("expected a time axis")
    shape = history.shape[1:]
    values = history.reshape(len(history), int(np.prod(shape)) if shape else 1)
    good = np.flatnonzero(np.isfinite(values).all(axis=1))
    if len(good):
        weights = _weights(method, tuple(good - len(values) + 1), horizon)
        pred = weights @ values[good]
    else:
        if method not in METHODS:
            raise ValueError(f"unknown method {method}")
        pred = np.full(values.shape[1], np.nan)
    return pred.reshape(shape) if shape else float(pred[0])


def issue(sequence, radii=None):
    """Produce a ledger indexed by origin; consume exactly one new row per update."""
    n = len(sequence)
    shape = (n, len(METHODS), len(HORIZONS))
    centers = np.full((*shape, *sequence.shape[1:]), np.nan)
    widths = np.full(shape, np.nan)
    ages = np.full(n, np.nan)
    complete = np.zeros(n, dtype=bool)
    recent_step = np.full(n, np.nan)
    history = []
    for i, measurement in enumerate(sequence):
        history.append(measurement)
        history = history[-4:]
        if len(history) != 4:
            continue
        values = np.asarray(history)
        good = np.flatnonzero(np.isfinite(values.reshape(4, -1)).all(axis=1))
        if not len(good):
            continue
        age = 3 - good[-1]
        ages[i] = age
        complete[i] = len(good) == 4
        if values.ndim == 1 and len(good) >= 2:
            recent_step[i] = values[good[-1]] - values[good[-2]]
        positions = tuple(good - 3)
        for m, method in enumerate(METHODS):
            for k, h in enumerate(HORIZONS):
                weights = _weights(method, positions, h)
                if not np.isfinite(weights).all():
                    continue
                centers[i, m, k] = np.tensordot(weights, values[good], axes=(0, 0))
                if radii is not None:
                    widths[i, m, k] = radii[m, k] * np.sqrt((h + age) / h)
    return dict(centers=centers, widths=widths, ages=ages, complete=complete, step=recent_step)


def compare(sequence, ledger):
    """Join issued forecasts to later measurements. Targets outside the clip stay missing."""
    centers = ledger["centers"]
    errors = np.full(centers.shape[:3], np.nan)
    available = np.zeros((len(sequence), len(HORIZONS)), dtype=bool)
    reversal = np.zeros_like(available)
    for k, h in enumerate(HORIZONS):
        future = sequence[h:]
        available[:-h, k] = np.isfinite(future.reshape(len(future), -1)).all(axis=1)
        delta = centers[:-h, :, k] - future[:, None]
        if sequence.ndim == 1:
            errors[:-h, :, k] = np.abs(delta)
            reversal[:-h, k] = (future - sequence[:-h]) * ledger["step"][:-h] < 0
        else:
            errors[:-h, :, k] = np.linalg.norm(delta, axis=-1).mean(axis=-1)
    return dict(**ledger, errors=errors, available=available, reversal=reversal)


def person_means(values, people):
    means = []
    for person in np.unique(people):
        sample = values[people == person]
        valid = sample[np.isfinite(sample)]
        if len(valid):
            means.append(valid.mean())
    return np.array(means)


def stats(values, people):
    """Mean of within-person means with a percentile participant bootstrap."""
    means = person_means(values, people)
    if not len(means):
        return dict(n=0, people=0, mean=None, ci95=None, person_range=None)
    sample = np.random.default_rng(2082).choice(means, (2000, len(means)))
    return dict(n=int(np.isfinite(values).sum()), people=len(means), mean=float(means.mean()),
                ci95=np.quantile(sample.mean(axis=1), [.025, .975]).tolist(),
                person_range=[float(means.min()), float(means.max())])


def quantile(values, people, q):
    """Each represented person's finite values have equal total mass."""
    good = np.isfinite(values)
    v, p = values[good], people[good]
    if not len(v):
        raise ValueError("missing calibration support")
    _, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
    weights = 1. / counts[inverse]
    order = np.argsort(v, kind="stable")
    total = weights[order].cumsum()
    return v[order[np.searchsorted(total, q * total[-1])]]


def calibrate(ledger, people, include):
    errors = ledger["errors"][include]
    people = people[include]
    scale = np.sqrt(1. + ledger["ages"][include, None] / HORIZONS)
    result = np.empty((len(METHODS), len(HORIZONS)))
    for m in range(len(METHODS)):
        for k in range(len(HORIZONS)):
            result[m, k] = quantile(errors[:, m, k] / scale[:, k], people, .90)
    return result


def alarm_choices(history, confidence, block_number, radius, confidence_floor):
    """Make all optional schedules before the first optional reading is available."""
    schedule = dict(none=0, uniform=1 + block_number % 5, latest=5)
    poor = (not np.isfinite(history).all() or not np.isfinite(confidence[-1])
            or confidence[-1] < confidence_floor)
    schedule["quality"] = 1 if poor else 5
    prediction = forecast(history[:-1], 1, "velocity")
    alarm = np.isfinite(prediction) and abs(history[-1] - prediction) > radius
    schedule["surprise"] = 1 if poor or alarm else 5
    return schedule


def feedback_read(history, slot, read):
    """Read at most once. Time 0 is the fourth prefix slot; predict time +6."""
    good = np.flatnonzero(np.isfinite(history))
    t = list(good - 3)
    v = list(history[good])
    used = False
    if slot:
        measurement = read(slot)
        if np.isfinite(measurement):
            t.append(slot)
            v.append(measurement)
            used = True
    if not v:
        return np.nan, np.nan, used
    latest = v[-1]
    velocity = latest
    if len(v) >= 2:
        velocity += (6 - t[-1]) * (v[-1] - v[-2]) / (t[-1] - t[-2])
    return velocity, latest, used


def feedback_clip(yaw, confidence, number, radius, floor):
    rows = []
    for block, start in enumerate(range(0, len(yaw) - 9, 10)):
        origin = start + 3
        history = yaw[start:origin + 1]
        schedule = alarm_choices(history, confidence[start:origin + 1], number + block, radius, floor)
        row = []
        for policy in POLICIES:
            slot = schedule[policy]
            pred, latest, used = feedback_read(history, slot, lambda j: yaw[origin + j])
            row.append((pred, slot, used, latest))
        target = yaw[origin + 6]  # every arm already issued and spent its read budget
        rows.append((row, target))
    return rows


def ordered_clip(data, shuffled_seed):
    """Keep each measurement intact while scrambling temporal position among valid slots."""
    seq = {target: np.asarray(data[target], dtype=float) for target in TARGETS}
    if shuffled_seed is not None:
        rng = np.random.default_rng(shuffled_seed)
        masks = [np.isfinite(a.reshape(len(a), -1)).all(axis=1) for a in seq.values()]
        signature = masks[0].astype(int) + 2 * masks[1]
        index = np.arange(len(signature))
        for group in np.unique(signature):
            good = np.flatnonzero(signature == group)
            index[good] = rng.permutation(good)
        seq = {key: a[index] for key, a in seq.items()}
    return seq


def run_role(inputs, radii=None, shuffled=False, archive=None):
    ledgers = {key: [] for key in TARGETS}
    all_people = []
    slots = []
    for person, visit, data in inputs:
        t = np.asarray(data["times"])
        if len(t) != 80 or not np.allclose(np.diff(t), .08):
            raise ValueError("unexpected nominal time schedule")
        seq = ordered_clip(data, 2082 + person * 3 + visit if shuffled else None)
        led = {key: issue(a, radii[key] if radii is not None else None) for key, a in seq.items()}
        if archive is not None:
            # Save the forecasts and issued radii before joining to any target.
            fields = {key + "_" + field: l[field] for key, l in led.items()
                      for field in ("centers", "widths", "ages")}
            np.savez_compressed(archive / f"p{person:02d}-v{visit}.npz", **fields)
        for key, a in seq.items():
            ledgers[key].append(compare(a, led[key]))
        all_people.extend([person] * len(t))
        slots.extend(range(len(t)))
    tables = {key: {field: np.concatenate([row[field] for row in rows]) for field in rows[0]}
              for key, rows in ledgers.items()}
    return tables, np.asarray(all_people), np.asarray(slots)


def summarize(table, people, slots, radius, sensitivity):
    errors = table["errors"]
    cells = {}
    for k, h in enumerate(HORIZONS):
        scheduled = (slots >= 3) & (slots + h < 80)
        seen = scheduled & table["available"][:, k]
        common = seen & table["complete"]
        cell = dict(scheduled=int(scheduled.sum()), observed_target=int(seen.sum()),
                    complete_observed=int(common.sum()), methods={})
        for m, method in enumerate(METHODS):
            err = errors[:, m, k]
            width = table["widths"][:, m, k]
            issued = scheduled & np.isfinite(width)
            good = np.isfinite(err)
            cover = np.where(good, (err <= width).astype(float), np.nan)
            miss = np.maximum(err - width, 0.)
            # Central interval score for yaw; for landmark balls report excess distance only.
            row = dict(issued=int(issued.sum()), issued_no_target=int((issued & ~seen).sum()),
                       target_no_prediction=int((seen & ~issued).sum()),
                       native=stats(err, people), common=stats(err[common], people[common]),
                       delta_persistence=stats((err - errors[:, 0, k])[common], people[common]),
                       error_quantiles_pooled=np.quantile(err[common], [.5, .9, .99]).tolist()
                       if common.any() else [],
                       radius=float(radius[m, k]),
                       radius_leave_calibrator_out=[float(sensitivity[:, m, k].min()),
                                                    float(sensitivity[:, m, k].max())],
                       coverage90=stats(cover, people), excess_radius=stats(miss, people))
            stale = seen & (table["ages"] > 0)
            row["stale"] = stats(err[stale], people[stale])
            row["stale_coverage"] = stats(cover[stale], people[stale])
            if table["centers"].ndim == 3:
                row["interval_score90"] = stats(2 * width + 20 * miss, people)
                rev = common & table["reversal"][:, k]
                row["reversal"] = stats(err[rev], people[rev])
                row["no_reversal"] = stats(err[common & ~rev], people[common & ~rev])
            cell["methods"][method] = row
        cells[str(h)] = cell
    return cells


def after_miss(table, people, slots):
    result = {}
    for m, method in enumerate(METHODS):
        err = table["errors"][:, m, 0]
        width = table["widths"][:, m, 0]
        # A forecast issued at t-1 is first comparable to the observation at t.
        # At that instant issue the next prediction before receiving t+1.
        last = np.roll(err, 1)
        last_width = np.roll(width, 1)
        valid = (slots >= 4) & np.isfinite(last) & np.isfinite(err)
        bad = valid & (last > last_width)
        ok = valid & ~bad
        result[method] = dict(after_miss=stats(err[bad], people[bad]),
                              after_covered=stats(err[ok], people[ok]),
                              next_covered_after_miss=stats((err <= width)[bad], people[bad]))
    return result


def feedback_summary(inputs, radius, floor, archive):
    rows, people = [], []
    for person, visit, data in inputs:
        blocks = feedback_clip(data["yaw"], data["confidence"], person * 24 + visit * 8,
                               radius, floor)
        for arm, target in blocks:
            rows.append((arm, target))
            people.append(person)
    people = np.asarray(people)
    values = np.array([arm for arm, _ in rows])
    target = np.array([v for _, v in rows])
    np.savez_compressed(archive / "feedback.npz", issued_and_choices=values, target=target, people=people)
    err = np.abs(values[:, :, 0] - target[:, None])
    valid = np.isfinite(err).all(axis=1)
    out = dict(blocks=len(target), targets=int(np.isfinite(target).sum()), common=int(valid.sum()),
               arms={}, surprise_vs_controls={})
    for i, policy in enumerate(POLICIES):
        slots = values[:, i, 1]
        out["arms"][policy] = dict(attempts=int((slots > 0).sum()),
                                   successful_reads=int(values[:, i, 2].sum()),
                                   chosen_slots=np.bincount(slots.astype(int), minlength=6).tolist(),
                                   native=stats(err[:, i], people),
                                   common=stats(err[valid, i], people[valid]),
                                   delta_no_read=stats((err[:, i] - err[:, 0])[valid], people[valid]))
        out["surprise_vs_controls"][policy] = stats((err[:, -1] - err[:, i])[valid], people[valid])
    # Compare the same single read under a different estimator. No new
    # observation, retimed read or change to the original success criterion.
    hold = np.abs(values[:, :, 3] - target[:, None])
    paired = valid & np.isfinite(hold).all(axis=1)
    out["exploratory_persistence_on_frozen_choices"] = {
        policy: dict(common=stats(hold[paired, i], people[paired]),
                     delta_no_read=stats((hold[:, i] - hold[:, 0])[paired], people[paired]),
                     delta_velocity_same_choice=stats((hold[:, i] - err[:, i])[paired], people[paired]),
                     surprise_minus_policy=stats((hold[:, -1] - hold[:, i])[paired], people[paired]))
        for i, policy in enumerate(POLICIES)}
    return out


def shape_decomposition(inputs, table, people, slots):
    """Exploratory exact decomposition of mean squared point error in image pixels."""
    future_points = np.concatenate([data["points"] for _, _, data in inputs])
    result = {}
    for k, h in enumerate(HORIZONS):
        valid = (slots >= 3) & (slots + h < 80) & table["complete"] & table["available"][:, k]
        displacement = table["centers"][valid, :, k] - future_points[np.flatnonzero(valid) + h, None]
        centroid = displacement.mean(axis=2)
        common = np.square(centroid).sum(axis=-1)
        within = np.square(displacement - centroid[:, :, None]).sum(axis=-1).mean(axis=-1)
        total = np.square(displacement).sum(axis=-1).mean(axis=-1)
        if not np.allclose(total, common + within):
            raise ValueError("squared-error decomposition failed")
        result[str(h)] = {
            m: {name: dict(mean=stats(loss[:, j], people[valid])["mean"],
                           delta_persistence=stats(loss[:, j]-loss[:, 0], people[valid]))
                for name, loss in (("centroid", common), ("relative", within), ("total", total))}
            for j, m in enumerate(METHODS)}
    return result


def centroid_alternative(inputs_cal, table, people, slots):
    # Hypothesis suggested by the 14-person decomposition. Score only on the seven
    # calibration identities. Use a translation of the latest observed configuration.
    measured = np.concatenate([data["points"] for _, _, data in inputs_cal])
    result = {}
    for k, h in enumerate(HORIZONS):
        # Both component forecasts were issued by the streaming prefix loop.
        last = table["centers"][:, 0, k]
        velocity = table["centers"][:, 1, k]
        issued = last + (velocity - last).mean(axis=1, keepdims=True)
        good = (slots >= 3) & (slots + h < 80) & table["complete"] & table["available"][:, k]
        future = measured[np.flatnonzero(good) + h]
        loss = np.linalg.norm(issued[good] - future, axis=-1).mean(axis=-1)
        result[str(h)] = dict(common=stats(loss, people[good]), comparisons={
            m: stats(loss-table["errors"][good, j, k], people[good]) for j,m in enumerate(METHODS)})
    return result


def gap_diagnostic(inputs, ordered, radii):
    """Withhold four successive scheduled prefix measurements, retain intact future targets."""
    masked = {key: [] for key in TARGETS}
    people = []
    for person, _, data in inputs:
        for key in TARGETS:
            original = np.asarray(data[key])
            observed = original.copy()
            observed[np.isin(np.arange(len(original)) % 16, (6, 7, 8, 9))] = np.nan
            masked[key].append(compare(original, issue(observed, radii[key])))
        people.extend([person] * len(data["yaw"]))
    people = np.array(people)
    out = {}
    for key, rows in masked.items():
        err = np.concatenate([r["errors"] for r in rows])
        width = np.concatenate([r["widths"] for r in rows])
        for m, method in enumerate(METHODS):
            stale = np.concatenate([r["ages"] > 0 for r in rows])
            good = np.isfinite(err[:, m, 0])
            cond = good & stale
            e = err[cond, m, 0]
            base = ordered[key]["errors"][:, m, 0]
            out.setdefault(key, {})[method] = dict(
                withhold_scorable=int(good.sum()), intact_scorable=int(np.isfinite(base).sum()),
                stale_error=stats(e, people[cond]),
                stale_delta_intact=stats(e - base[cond], people[cond]),
                stale_coverage=stats(e <= width[cond, m, 0], people[cond]))
    return out


def calibration_gaps(table, people, slots, folds):
    # Calibration subjects with gaps get their radius only from the other six people.
    errors = table["errors"][:, :, 0]
    scheduled = (slots >= 3) & (slots < 79)
    seen = scheduled & table["available"][:, 0]
    stale = seen & (table["ages"] > 0)
    width = np.full_like(errors, np.nan)
    for i, p in enumerate(np.unique(people)):
        subset = people == p
        width[subset] = folds[i, :, 0] * np.sqrt(1 + table["ages"][subset, None])
    return dict(scheduled=int(scheduled.sum()), target_missing=int((scheduled & ~seen).sum()),
                stale_observed_targets=int(stale.sum()),
                people_with_stale=int(len(np.unique(people[stale]))),
                methods={method: dict(target_no_prediction=int((seen & ~np.isfinite(errors[:, m])).sum()),
                                      stale_error=stats(errors[stale, m], people[stale]),
                                      stale_coverage=stats(np.where(np.isfinite(errors[stale, m]),
                                          errors[stale, m] <= width[stale, m], np.nan), people[stale]))
                         for m, method in enumerate(METHODS)})


def benchmark():
    """Repeated warm calls on fabricated data; excludes detection and frame acquisition."""
    history = np.array([.1, .12, .17, .19])
    result = {}
    for method in METHODS:
        forecast(history, 1, method)
        batches = []
        for _ in range(9):
            start = perf_counter_ns()
            for _ in range(300):
                forecast(history, 1, method)
            batches.append((perf_counter_ns() - start) / 300 / 1000)
        result[method] = dict(us_median=float(np.median(batches)), us_batch_range=[min(batches), max(batches)])
    return result


def run(inputs_cal, inputs_assess, archive):
    archive.mkdir(parents=True, exist_ok=True)
    tables_cal, people_cal, slots_cal = run_role(inputs_cal)
    cal_ids = np.unique(people_cal)
    assess_ids = np.unique([p for p, _, _ in inputs_assess])
    if len(cal_ids) != 7 or len(assess_ids) != 14 or np.intersect1d(cal_ids, assess_ids).size:
        raise ValueError("expected 7 disjoint calibration and 14 assessment people")
    for rows in (inputs_cal, inputs_assess):
        pairs = [(p, v) for p, v, _ in rows]
        expected = {(p, v) for p, _, _ in rows for v in range(3)}
        if len(pairs) != len(expected) or set(pairs) != expected:
            raise ValueError("each participant must supply exactly the scheduled three visits")
    radii, folds = {}, {}
    for key in TARGETS:
        radii[key] = calibrate(tables_cal[key], people_cal, np.ones(len(people_cal), bool))
        folds[key] = np.array([calibrate(tables_cal[key], people_cal, people_cal != p) for p in cal_ids])
    confidence = np.concatenate([d["confidence"] for _, _, d in inputs_cal])
    conf_floor = quantile(confidence, people_cal, .25)
    tables, people, slots = run_role(inputs_assess, radii, archive=archive)
    shuffled, _, _ = run_role(inputs_assess, radii, shuffled=True)
    out = dict(calibration_people=7, assessment_people=14, visits_per_person=3,
               assessment_slots=len(people), confidence_lower_quartile=float(conf_floor),
               ordered={}, order_disrupted={}, leave_calibrator_out_coverage={})
    for key in TARGETS:
        out["ordered"][key] = summarize(tables[key], people, slots, radii[key], folds[key])
        out["order_disrupted"][key] = {}
        for k, h in enumerate(HORIZONS):
            common = tables[key]["complete"] & tables[key]["available"][:, k]
            err = shuffled[key]["errors"][common, :, k]
            ordered = tables[key]["errors"][common, :, k]
            out["order_disrupted"][key][str(h)] = {
                method: dict(common=stats(err[:, m], people[common]),
                             delta_ordered=stats(err[:, m] - ordered[:, m], people[common]))
                for m, method in enumerate(METHODS)}
        loo = []
        for fold in folds[key]:
            err = tables[key]["errors"]
            scale = np.sqrt(1 + tables[key]["ages"][:, None] / HORIZONS)
            cov = np.where(np.isfinite(err), err <= fold * scale[:, None, :], np.nan)
            loo.append([[person_means(cov[:, m, k], people).mean() for k in range(len(HORIZONS))]
                        for m in range(len(METHODS))])
        out["leave_calibrator_out_coverage"][key] = {
            method: {str(h): [float(np.min(loo, axis=0)[m, k]), float(np.max(loo, axis=0)[m, k])]
                     for k, h in enumerate(HORIZONS)} for m, method in enumerate(METHODS)}
    out["recovery_yaw"] = after_miss(tables["yaw"], people, slots)
    out["feedback_yaw"] = feedback_summary(inputs_assess, radii["yaw"][1, 0], conf_floor, archive)
    out["exploratory_squared_landmark_error"] = shape_decomposition(inputs_assess, tables["points"], people, slots)
    out["post_hoc_centroid_only_calibration_people"] = centroid_alternative(
        inputs_cal, tables_cal["points"], people_cal, slots_cal)
    out["digital_withholding_80ms"] = gap_diagnostic(inputs_assess, tables, radii)
    out["calibration_only_physical_gaps_80ms"] = {
        key: calibration_gaps(tables_cal[key], people_cal, slots_cal, folds[key]) for key in TARGETS}
    return out


def exposure_check(inputs):
    """Secondary digital stress. Re-measure a transformed target after issuing forecasts."""
    from io import BytesIO
    from PIL import Image
    import torch
    from research.temporal import source

    roster, entries = source.roster()
    torch.set_num_threads(4)
    detector, _ = source.models()
    people, records, status, clipped = [], [], [], []
    gains = (.5, 1., 1.5)
    by_visit = {(p, v): data for p, v, data in inputs}
    with torch.inference_mode():
        for p in sorted({p for p, _, _ in inputs}):
            with source.open_archive(entries[roster[p]]) as archive:
                for visit, name in enumerate(source.CLIPS):
                    data = by_visit[p, visit]
                    names = source.schedule(source.members(archive.namelist(), roster[p], name))
                    for target in (25, 55):
                        issued = {k: [forecast(data[k][target-4:target], 1, m) for m in METHODS]
                                  for k in TARGETS}
                        vals = np.full((len(gains), 2, len(METHODS)), np.nan)
                        ok = np.zeros(len(gains), bool)
                        saturated = np.full(len(gains), np.nan)
                        if names[target] is not None:
                            with Image.open(BytesIO(archive.read(names[target]))) as image:
                                rgb = np.array(image)
                            for gi, gain in enumerate(gains):
                                scaled = np.rint(rgb.astype(float) * gain)
                                saturated[gi] = np.mean(scaled > 255)
                                code, measures = source.observation(
                                    Image.fromarray(np.uint8(np.clip(scaled, 0, 255))), detector)
                                if gain == 1. and ((code == "ok") != np.isfinite(data["yaw"][target])):
                                    raise ValueError("native target acceptance failed to reproduce")
                                if code != "ok":
                                    continue
                                pts, _, yaw, _, _ = measures
                                if gain == 1. and not (np.allclose(data["points"][target], pts)
                                                        and np.isclose(data["yaw"][target], yaw)):
                                    raise ValueError("native measurement failed to reproduce")
                                ok[gi] = True
                                vals[gi, 0] = np.abs(np.asarray(issued["yaw"]) - yaw)
                                vals[gi, 1] = np.linalg.norm(issued["points"] - pts, axis=-1).mean(axis=-1)
                        records.append(vals)
                        people.append(p)
                        status.append(ok)
                        clipped.append(saturated)
    errors, people = np.asarray(records), np.asarray(people)
    return dict(scheduled=len(people), target_slots=[25, 55], gains={
        str(gain): dict(localized=int(np.sum(status, axis=0)[gi]),
                        mean_channel_fraction_clipped=float(np.nanmean(clipped, axis=0)[gi]),
                        targets={key: {m: dict(native=stats(errors[:, gi, j, mi], people),
                                               paired_delta_unmodified=stats(
                                                   errors[:, gi, j, mi] - errors[:, 1, j, mi], people))
                                       for mi, m in enumerate(METHODS)}
                                 for j, key in enumerate(TARGETS)}) for gi, gain in enumerate(gains)})


def main():
    from research.temporal.source import clips

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.benchmark:
        print(json.dumps(benchmark(), indent=2))
        return
    fields = ("times", "points", "yaw", "confidence")
    cal = list(clips("calibration", fields=fields))
    assess = list(clips("assessment", fields=fields))
    out = run(cal, assess, PRIVATE)
    out["digital_exposure_target_stress"] = exposure_check(assess)
    PUBLIC.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
