"""Participant-weighted and directed-pair accounting on sealed Phase 1D forecasts."""

import numpy as np

from .study import ARMS, fractions, normalize, own


def mean(x, axis=None):
    x = np.asarray(x, dtype=float)
    n = np.isfinite(x).sum(axis=axis)
    return np.divide(np.nansum(x, axis=axis), n, out=np.full(np.shape(n), np.nan), where=n > 0)


def number(x):
    return float(x) if np.isfinite(x) else None


def interval(samples):
    valid = samples[np.isfinite(samples)]
    return np.percentile(valid, [2.5, 97.5]).tolist() if valid.size else [None, None]


def cutoff(wrong):
    values = np.sort(wrong[np.isfinite(wrong)])[::-1]
    if not len(values):
        raise ValueError('no calibration wrong scores')
    rank = len(values) // 100
    return float(np.nextafter(values[rank], np.inf))


def wrong(scores):
    return scores[~np.eye(len(scores), dtype=bool)]


def common_panel(panel):
    scores = panel[0]
    # Secondary spherical check must never change the primary estimand.
    mask = np.logical_and.reduce([np.isfinite(scores[m]) for m in ARMS if m != 'slerp'])
    return {m: np.where(mask, scores[m], np.nan) for m in ARMS}


def breakdown(panel, paired):
    scores, observed, inputs, donors = panel
    shape = scores['A'].shape
    f = fractions(inputs['reference_pose'], inputs['query_pose'])
    complete = np.isfinite(normalize(inputs['enroll'])).all(axis=(1, 2))
    criteria = dict(incomplete_gallery=~complete[:, None, None, None],
                    unavailable_return=~np.isfinite(observed).all(axis=-1)[None],
                    unsupported_bracket=~(np.isfinite(f) & (f > 0) & (f < 1)),
                    unavailable_comparator=~np.isfinite(paired['A']))
    pending = np.ones(shape, dtype=bool)
    result = {}
    for name, flag in criteria.items():
        lost = pending & flag
        result[name] = [int(own(lost).sum()), int(wrong(lost).sum())]
        pending &= ~lost
    result['scored'] = [int(own(pending).sum()), int(wrong(pending).sum())]
    native = np.isfinite(scores['A'])
    result['A_native_scored'] = [int(own(native).sum()), int(wrong(native).sum())]
    donor_probe = donors[:, None] == np.arange(len(donors))[None]
    result['control_donor_equals_wrong_probe'] = int((pending & donor_probe[:, :, None, None]).sum())
    return result


def conditional_rate(errors, support, weights):
    count, n = int(errors.sum()), int(support.sum())
    numerator, denominator = weights @ errors, weights @ support
    samples = np.divide(numerator, denominator, out=np.full(len(weights), np.nan), where=denominator > 0)
    return dict(errors=count, scored=n, rate=count/n if n else None, interval95=interval(samples))


def person_estimate(values, weights):
    valid = np.isfinite(values)
    num = weights @ np.nan_to_num(values)
    den = weights @ valid.astype(int)
    reps = np.divide(num, den, out=np.full(len(weights), np.nan), where=den > 0)
    return dict(mean=number(mean(values)), people=int(valid.sum()), interval95=interval(reps))


def stratified_weights(sizes):
    rng = np.random.default_rng(1201)
    person, edge = [], []
    for n in sizes:
        w = rng.multinomial(n, np.full(n, 1/n), size=2000)
        person.append(w)
        pair = (w[:, :, None] * w[:, None, :])[:, ~np.eye(n, dtype=bool)]
        edge.append(pair)
    return np.concatenate(person, axis=1), np.concatenate(edge, axis=1)


def error_counts(arrays, thresholds, genuine):
    errors, support = [], []
    for scores, threshold in zip(arrays, thresholds):
        values = own(scores) if genuine else wrong(scores)
        valid = np.isfinite(values)
        fail = values < threshold if genuine else values >= threshold
        errors.append((valid & fail).sum(axis=(1, 2)))
        support.append(valid.sum(axis=(1, 2)))
    return np.concatenate(errors), np.concatenate(support)


def decision_rates(arrays, cuts, person_w, edge_w):
    output = {}
    for genuine, weights, label in [(True, person_w, 'genuine'), (False, edge_w, 'wrong')]:
        errors, support = error_counts(arrays, cuts, genuine)
        rate = conditional_rate(errors, support, weights)
        scheduled = sum((own(s) if genuine else wrong(s)).size for s in arrays)
        rate.update(scheduled=scheduled, unscored=scheduled-rate['scored'])
        if genuine:
            rate['fail_closed_rejection_rate'] = (rate['errors'] + rate['unscored']) / scheduled
        else:
            rate['acceptance_per_scheduled_claim'] = rate['errors'] / scheduled
        output[label] = rate
    return output


def transitions(a, b, ca, cb):
    result = {}
    for fn, name in [(own, 'genuine'), (wrong, 'wrong')]:
        changed = np.zeros(2, dtype=int)
        for x, y, t, u in zip(a, b, ca, cb):
            x, y = fn(x), fn(y)
            keep = np.isfinite(x) & np.isfinite(y)
            changed += [np.sum(keep & (x >= t) & (y < u)), np.sum(keep & (x < t) & (y >= u))]
        result[name + '_accepted_to_rejected_then_reverse'] = changed.tolist()
    return result


def comparisons(losses, weights, arrays, thresholds):
    pairs = [('slerp', 'D'), ('D', 'A'), ('E_ridge', 'E_mean'), ('F_ridge', 'F_mean')]
    for tag in ['mean', 'ridge']:
        pairs.extend([('F_' + tag, comparator) for comparator in
                      ['E_' + tag, 'D', 'A', 'donor_' + tag, 'swap_' + tag, 'full_' + tag]])
    result = {}
    for a, b in pairs:
        delta = losses[a] - losses[b]
        per_person = mean(delta, axis=(1, 2))
        out = person_estimate(per_person, weights)
        baseline = mean(mean(np.where(np.isfinite(delta), losses[b], np.nan), axis=(1, 2)))
        out['relative_loss_reduction'] = number(-mean(per_person) / baseline) if baseline > 0 else None
        out['improved_tied_regressed'] = [int(op(per_person, 0).sum()) for op in (np.less, np.equal, np.greater)]
        out['delta_by_target'] = [number(x) for x in mean(mean(delta, axis=1), axis=0)]
        visits = mean(delta, axis=2)
        out['delta_by_visit'] = [number(x) for x in mean(visits, axis=0)]
        both = np.isfinite(visits).all(axis=1)
        out['both_visits_improved_of_paired_people'] = [int((visits[both] < 0).all(axis=1).sum()), int(both.sum())]
        out['shipped_changes_from_comparator'] = transitions(arrays[b], arrays[a], [.6]*3, [.6]*3)
        out['calibrated_changes_from_comparator'] = transitions(arrays[b], arrays[a], thresholds[b], thresholds[a])
        result[f'{a}_minus_{b}'] = out
    return result


def summarize(panels):
    held = [common_panel(p['held']) for p in panels]
    cal = [common_panel(p['cal']) for p in panels]
    arrays = {arm: [p[arm] for p in held] for arm in ARMS}
    sizes = [len(p['A']) for p in held]
    person_w, edge_w = stratified_weights(sizes)
    losses, thresholds, methods = {}, {}, {}
    for arm, blocks in arrays.items():
        loss = np.concatenate([1 - own(b) for b in blocks])
        losses[arm] = loss
        cuts = [cutoff(wrong(c[arm])) for c in cal]
        thresholds[arm] = cuts
        margins, wrong_sums, wrong_counts = [], [], []
        for b in blocks:
            not_self = ~np.eye(len(b), dtype=bool)[:, :, None, None]
            competitors = np.where(not_self & np.isfinite(b), b, -np.inf)
            top = np.max(competitors, axis=0)
            margins.append(np.where(np.isfinite(top), own(b) - top, np.nan))
            w = wrong(b)
            wrong_sums.append(np.nansum(w)); wrong_counts.append(np.isfinite(w).sum())
        margin = np.concatenate(margins)
        methods[arm] = dict(loss=person_estimate(mean(loss, axis=(1, 2)), person_w),
            loss_by_target=[number(x) for x in mean(mean(loss, axis=1), axis=0)],
            loss_by_direction=[number(mean(mean(loss[:, :, s], axis=(1, 2)))) for s in (slice(0, 2), slice(2, 4))],
            loss_by_visit=[number(x) for x in mean(mean(loss, axis=2), axis=0)],
            cosine_nearest_wrong_margin=person_estimate(mean(margin, axis=(1, 2)), person_w),
            queries_with_margin=int(np.isfinite(margin).sum()),
            mean_wrong_similarity=number(sum(wrong_sums)/sum(wrong_counts)) if sum(wrong_counts) else None,
            cutoffs=cuts, calibration_wrong_errors_and_scored=[
                [int((wrong(c[arm]) >= t).sum()), int(np.isfinite(wrong(c[arm])).sum())] for c,t in zip(cal,cuts)],
            shipped=decision_rates(blocks, [.6]*3, person_w, edge_w),
            calibrated=decision_rates(blocks, cuts, person_w, edge_w))
    paired = comparisons(losses, person_w, arrays, thresholds)
    gates = {}
    for tag in ['mean','ridge']:
        criteria = {}
        for comparator in ['E_' + tag, 'D', 'donor_' + tag, 'swap_' + tag]:
            r = paired[f'F_{tag}_minus_{comparator}']
            upper = r['interval95'][1]
            criteria[comparator] = (upper is not None and upper < 0 and
                                    (comparator not in ('E_' + tag,'D') or r['mean'] <= -.005))
        gates[tag] = criteria
    # Common query support in both visits, same person and same target.
    repeat = []
    for p, b in zip(panels, arrays['A']):
        y = p['held'][1]
        stable = np.sum(y[:, 0] * y[:, 1], axis=-1)
        repeat.append(np.where(np.isfinite(own(b)).all(axis=1), stable, np.nan))
    repeat = np.concatenate(repeat)
    counts = [breakdown(p['held'], block) for p, block in zip(panels, held)]
    return dict(group_sizes=sizes, coverage_ordered_reasons_and_native_A=counts,
                shared_geometry_control='slerp', methods=methods, paired=paired,
                gate_components=gates, return_repeatability=dict(paired_person_targets=int(np.isfinite(repeat).sum()),
                mean_cosine=person_estimate(mean(repeat, axis=1), person_w)))
