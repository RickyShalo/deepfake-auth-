"""Paired identity experiment. All enrollment/probe identifiers stay private."""

from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np


CHANGED = ("directional", "shadow", "low_light", "exposure")
CONDITIONS = ("ordinary", *CHANGED, "lamp_off")
FIXED = {"A": 0.60, "B": 0.60}
FMR_TARGET = 0.01


@dataclass(frozen=True, slots=True)
class Claim:
    probe_id: str
    subject: str
    gallery: str
    session: str
    condition: str
    a: float | None
    b: float | None


class _Panel:
    """Keep unavailable scores as NaN on the complete scheduled claim grid."""

    def __init__(self, claims):
        if not claims:
            raise ValueError("no scheduled comparisons")
        people = sorted({c.subject for c in claims})
        self.size = len(people)
        index = {p: i for i, p in enumerate(people)}
        metadata = {}
        seen = set()
        for c in claims:
            info = c.subject, c.session, c.condition
            if c.condition not in CONDITIONS or metadata.setdefault(c.probe_id, info) != info:
                raise ValueError("unknown condition or inconsistent probe metadata")
            key = c.probe_id, c.gallery
            if key in seen or c.gallery not in index:
                raise ValueError("duplicate claim or unexpected gallery identity")
            seen.add(key)
        if len(seen) != len(metadata) * self.size:
            raise ValueError("missing scheduled probe/gallery combinations")

        self.subject = np.array([index[c.subject] for c in claims])
        self.gallery = np.array([index[c.gallery] for c in claims])
        probe_index = {key: i for i, key in enumerate(metadata)}
        self.probe = np.array([probe_index[c.probe_id] for c in claims])
        self.genuine = self.subject == self.gallery
        self.condition = np.array([CONDITIONS.index(c.condition) for c in claims], dtype=np.int8)
        self.scores = {}
        for arm in FIXED:
            values = [getattr(c, arm.lower()) for c in claims]
            if any(v is not None and (not np.isfinite(v) or abs(v) > 1.00001) for v in values):
                raise ValueError("scores must be finite cosines or None")
            self.scores[arm] = np.array(values, dtype=np.float64)

        attempts = Counter(metadata.values())
        sessions = Counter((person, condition) for person, _, condition in attempts)
        self.within = np.array([
            1.0 / (attempts[c.subject, c.session, c.condition] * sessions[c.subject, c.condition])
            for c in claims
        ])
        self.scheduled_conditions = np.zeros((self.size, len(CONDITIONS)), dtype=bool)
        self.scheduled_conditions[self.subject, self.condition] = True

    def weights(self, conditions):
        # A participant and each ordered impostor dyad get unit total mass per
        # stratum. Within that mass average scheduled conditions, sessions, probes.
        selected = [CONDITIONS.index(c) for c in conditions]
        counts = self.scheduled_conditions[:, selected].sum(axis=1)
        return np.where(np.isin(self.condition, selected),
                        self.within / np.maximum(1, counts[self.subject]), 0.0)


def _ordered_impostors(panel, arm):
    scores = panel.scores[arm]
    valid = np.flatnonzero(~panel.genuine & np.isfinite(scores))
    return valid[np.argsort(scores[valid])[::-1]]


def _cutoff(descending_scores, weights):
    # Exclude the entire tie group containing the first over-budget observation.
    # The small tolerance permits mathematical equality at exactly one percent.
    over = np.cumsum(weights) > (FMR_TARGET + 1e-14) * weights.sum()
    return float(np.nextafter(descending_scores[np.flatnonzero(over)[0]], np.inf))


def calibrate(dev_claims):
    """Inclusive cut just above the first tied score exceeding the dev error budget."""
    panel = _Panel(dev_claims)
    weights = panel.weights(CONDITIONS)
    cutoffs = {}
    for arm, scores in panel.scores.items():
        ordered = _ordered_impostors(panel, arm)
        if not len(ordered):
            raise ValueError(f"arm {arm} has no scored development impostors")
        cutoffs[arm] = _cutoff(scores[ordered], weights[ordered])
    return cutoffs


def stability(dev_claims):
    """Leave out both endpoints of one development person when refitting a cutoff.

    Score that person's impostor probes against the remaining enrolled people.
    Quantiles are across people and describe local sensitivity, not confidence limits.
    """
    panel = _Panel(dev_claims)
    weights = panel.weights(CONDITIONS)
    result = {"participants": panel.size}
    for arm, scores in panel.scores.items():
        ordered = _ordered_impostors(panel, arm)
        descending, mass = scores[ordered], weights[ordered]
        subjects, galleries = panel.subject[ordered], panel.gallery[ordered]
        cuts, rates = [], []
        for person in range(panel.size):
            test = subjects == person
            train = ~test & (galleries != person)
            if not train.any():
                continue
            cutoff = _cutoff(descending[train], mass[train])
            cuts.append(cutoff)
            if test.any():
                rates.append(float(np.average(descending[test] >= cutoff, weights=mass[test])))

        def across_people(values):
            if not values:
                return None
            return dict(zip(("p025", "p50", "p975"), map(float, np.quantile(values, [.025, .5, .975]))),
                        mean=float(np.mean(values)))
        result[arm] = dict(defined_cutoffs=len(cuts), defined_probe_fmrs=len(rates),
                           cutoff=across_people(cuts), heldout_probe_fmr=across_people(rates))
    return result


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def _distribution(values, weights):
    if not len(values):
        return None
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights)
    quantiles = values[np.searchsorted(cumulative, cumulative[-1] * np.array([.05, .5, .95]))]
    return dict(mean=float(np.average(values, weights=weights)),
                p05=float(quantiles[0]), p50=float(quantiles[1]), p95=float(quantiles[2]))


def _ranking(scores, genuine, weights):
    if not genuine.any() or genuine.all():
        return dict(roc_auc=None, eer=None)
    # Sweep distinct thresholds together. Tied scores get half credit in AUC.
    levels, group = np.unique(scores, return_inverse=True)
    def cumulative(mask):
        mass = np.bincount(group[mask], weights=weights[mask], minlength=len(levels))
        return np.r_[0.0, np.cumsum(mass[::-1]) / mass.sum()]
    tpr, fmr = cumulative(genuine), cumulative(~genuine)
    tpr[-1] = fmr[-1] = 1.0
    difference = fmr + tpr - 1
    high = int(np.flatnonzero(difference >= 0)[0])
    low = high - 1
    fraction = -difference[low] / (difference[high] - difference[low])
    return dict(roc_auc=float(np.trapz(tpr, fmr)),
                eer=float(fmr[low] + fraction * (fmr[high] - fmr[low])))


def _rates(scores, threshold, weights, genuine):
    rates = {}
    for positive, rate_name in ((True, "fnmr"), (False, "fmr")):
        scheduled = (genuine == positive) & (weights > 0)
        scored = scheduled & np.isfinite(scores)
        accepted = scores >= threshold       # NaN gives a denial.
        wrong = (~accepted if positive else accepted)
        rates[rate_name] = dict(
            conditional=_ratio(weights[scored & wrong].sum(), weights[scored].sum()),
            operational=_ratio(weights[scheduled & wrong].sum(), weights[scheduled].sum()),
            score_coverage=_ratio(weights[scored].sum(), weights[scheduled].sum()),
            scheduled=int(scheduled.sum()), scored=int(scored.sum()),
            conditional_errors=int((scored & wrong).sum()),
            operational_errors=int((scheduled & wrong).sum()))
    return rates


def _changes(panel, weights, rule):
    result = {}
    for positive, label in ((True, "genuine"), (False, "different_person")):
        rows = (panel.genuine == positive) & (weights > 0)
        a = (panel.scores["A"] >= rule["A"]) == positive
        b = (panel.scores["B"] >= rule["B"]) == positive
        result[label] = {
            name: int((rows & kind).sum()) for name, kind in (
                ("repaired", (~a & b)), ("regressed", (a & ~b)),
                ("unchanged_correct", (a & b)), ("unchanged_error", (~a & ~b)))}
    return result


def _stratum(panel, weights, rules):
    result = {}
    for arm, scores in panel.scores.items():
        scored = (weights > 0) & np.isfinite(scores)
        result[arm] = data = _ranking(scores[scored], panel.genuine[scored], weights[scored])
        for label, match in (("genuine", panel.genuine), ("different_person", ~panel.genuine)):
            included = scored & match
            data[label] = _distribution(scores[included], weights[included])
        data["mean_cosine_gap"] = (data["genuine"]["mean"] - data["different_person"]["mean"]
                                   if data["genuine"] and data["different_person"] else None)
        for name, rule in rules.items():
            data[name] = _rates(scores, rule[arm], weights, panel.genuine)
            false_match = scored & ~panel.genuine & (scores >= rule[arm])
            data[name]["fmr"]["distinct_false_match_probe_images"] = len(np.unique(panel.probe[false_match]))
            data[name]["fmr"]["distinct_false_match_probe_people"] = len(np.unique(panel.subject[false_match]))
            data[name]["fmr"]["distinct_false_match_gallery_people"] = len(np.unique(panel.gallery[false_match]))
    result["paired_decisions"] = {name: _changes(panel, weights, rule)
                                  for name, rule in rules.items()}
    common = (weights > 0) & np.isfinite(panel.scores["A"]) & np.isfinite(panel.scores["B"])
    shift = panel.scores["B"] - panel.scores["A"]
    result["paired_cosine_change"] = {
        label: _distribution(shift[common & mask], weights[common & mask])
        for label, mask in (("genuine", panel.genuine), ("different_person", ~panel.genuine))}
    return result


def decisions(claims, thresholds):
    """Private observation-level ledger, operational rule (unavailable = denied)."""
    _check_thresholds(thresholds)
    for c in claims:
        for name, rule in (("fixed", FIXED), ("calibrated", thresholds)):
            a = c.a is not None and c.a >= rule["A"]
            b = c.b is not None and c.b >= rule["B"]
            genuine = c.subject == c.gallery
            change = "unchanged_correct" if a == genuine else "unchanged_error"
            if a != b:
                change = "repaired" if b == genuine else "regressed"
            yield dict(**asdict(c), genuine=genuine, rule=name, accept_A=bool(a),
                       accept_B=bool(b), change=change)


def _resampled_rate(panel, weights, genuine, scores, cutoff, multiplicities):
    """Accumulate each participant or directed dyad once, before resampling."""
    use = panel.genuine if genuine else ~panel.genuine & np.isfinite(scores)
    wrong = ~(scores >= cutoff) if genuine else scores >= cutoff
    if genuine:
        index = panel.subject[use]
        size = panel.size
    else:
        index = (panel.subject[use] * panel.size) + panel.gallery[use]
        size = panel.size ** 2

    def total(w):
        cells = np.bincount(index, weights=w[use], minlength=size)
        if genuine:
            return multiplicities @ cells
        cells = cells.reshape(panel.size, panel.size)
        # Cloned participants never form new impostor pairs with themselves.
        return np.sum((multiplicities @ cells) * multiplicities, axis=1)

    denominator, errors = total(weights), total(weights * wrong)
    return np.divide(errors, denominator, out=np.full(len(errors), np.nan), where=denominator > 0)


def _interval(values):
    point = values[0]
    valid = values[1:][np.isfinite(values[1:])]
    # The experiment requires enough usable draws for nominal percentile limits.
    enough = len(valid) >= max(2, int(np.ceil(.95 * (len(values) - 1))))
    bounds = np.quantile(valid, [.025, .975]).tolist() if enough else None
    return dict(estimate=float(point) if np.isfinite(point) else None, ci95=bounds,
                valid_replicates=len(valid),
                degenerate=bool(valid.max() - valid.min() < 1e-14) if len(valid) else None)


def _check_thresholds(thresholds):
    if set(thresholds) != set(FIXED) or not all(np.isfinite(v) for v in thresholds.values()):
        raise ValueError("expected finite A and B development thresholds")


def summarize(claims, thresholds, *, replicates=2000, seed=1731):
    """Fixed development cutoffs and paired, participant-resampled percentile CIs."""
    _check_thresholds(thresholds)
    if replicates < 0:
        raise ValueError("replicates must be nonnegative")
    panel = _Panel(claims)
    rules = {"fixed": FIXED, "calibrated": thresholds}
    groups = {"all": CONDITIONS, "changed": CHANGED, **{c: [c] for c in CONDITIONS}}
    strata = {name: _stratum(panel, panel.weights(conditions), rules)
              for name, conditions in groups.items()}

    n = panel.size
    draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=replicates)
    # Include the unresampled panel once for the point estimate.
    samples = np.vstack((np.ones(n), draws))
    intervals = {}
    for name, rule in rules.items():
        intervals[name] = targets = {}
        for group in ("all", "changed", "ordinary"):
            genuine = group != "all"
            weights = panel.weights(groups[group])
            rates = {arm: _resampled_rate(panel, weights, genuine, scores, rule[arm], samples)
                     for arm, scores in panel.scores.items()}
            metric = "operational_fnmr" if genuine else "conditional_fmr"
            targets[f"{group}_{metric}_delta"] = _interval(rates["B"] - rates["A"])
            if not genuine:
                targets["all_conditional_fmr_B"] = _interval(rates["B"])
    return dict(participants=n, scheduled_claims=len(claims), thresholds=rules, strata=strata,
                bootstrap=dict(seed=seed, replicates=replicates),
                paired_intervals=intervals)
