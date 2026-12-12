"""Withheld-view FaceNet predictions. All vectors live in the encoder's original axes.

Enrollment axes are person, [negative endpoint, frontal, positive endpoint], feature.
Training returns are person, later visit, target, feature. Query fractions have
shape (gallery person, ..., target) and measure distance from frontal as a
fraction of that gallery's interval on the specified side. The nominal signed
target list fixes the response slot and side. Only strictly interior, finite
fractions represent withheld, bracketed observations.
"""

from dataclasses import dataclass

import numpy as np


BASELINES = ("mean", "ridge")
METHODS = ("A", "B", "C", "D", "E_mean", "F_mean", "E_ridge", "F_ridge",
           "full_mean", "donor_mean", "swap_mean", "full_ridge", "donor_ridge", "swap_ridge")


def _unit(x):
    """Return unit vectors, with NaN for missing or numerically undefined directions."""
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.full_like(x, np.nan),
                     where=np.isfinite(norm) & (norm > 1e-12))


def _gallery(enroll):
    raw = np.asarray(enroll, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[1] != 3 or raw.shape[2] == 0:
        raise ValueError("enroll requires three signed views and a nonempty feature axis")
    views = _unit(raw)
    mean = _unit(views.mean(axis=1))
    # Every method requires a common, complete, representable three-view gallery.
    valid = np.isfinite(mean).all(axis=-1)
    views[~valid] = np.nan
    anchors = np.concatenate([views[:, 1], mean], axis=1) / np.sqrt(2.0)
    return views, mean, anchors


def _targets(target_ratios):
    targets = np.asarray(target_ratios, dtype=np.float64)
    if (targets.ndim != 1 or not len(targets) or not np.isfinite(targets).all()
            or not ((0 < abs(targets)) & (abs(targets) < 1)).all()
            or len(np.unique(targets)) != len(targets)):
        raise ValueError("target_ratios requires distinct, signed, interior nominal ratios")
    return targets


def _interior(fractions):
    return np.isfinite(fractions) & (fractions > 0) & (fractions < 1)


@dataclass
class _Response:
    """One unpenalized mean, with a dual ridge correction on complete donor rows."""
    intercept: np.ndarray
    center: np.ndarray
    centered_anchors: np.ndarray
    dual: np.ndarray

    def apply(self, anchors):
        mean = np.broadcast_to(self.intercept, (len(anchors), self.intercept.size))
        ridge = mean + ((anchors - self.center) @ self.centered_anchors.T) @ self.dual
        return mean, ridge


def _fit_responses(anchors, changes):
    responses = []
    for slot in changes.transpose(1, 0, 2):
        valid = np.isfinite(anchors).all(axis=1) & np.isfinite(slot).all(axis=1)
        x, y = anchors[valid], slot[valid]
        if len(y):
            center, intercept = x.mean(axis=0), y.mean(axis=0)
            xc = x - center
            dual = np.linalg.solve(xc @ xc.T + np.eye(len(x)), y - intercept)
        else:
            center, intercept = np.zeros(anchors.shape[1]), np.full(changes.shape[-1], np.nan)
            xc, dual = x, y
        responses.append(_Response(intercept, center, xc, dual))
    return responses


def _apply_responses(responses, anchors):
    # Return (baseline, person, response slot, embedding component).
    pairs = [response.apply(anchors) for response in responses]
    return np.stack(pairs, axis=2)


def _terms(views, response, side):
    # Last two response slots describe expected enrollment endpoint changes.
    actual = views[:, [0, 2]] - views[:, 1, None]
    residuals = actual - response[:, :, -2:]
    base = views[:, 1, None] + response[:, :, :-2]
    return base, residuals[:, :, side], residuals[:, :, 1 - side]


@dataclass
class Model:
    targets: np.ndarray
    responses: list
    reliability: dict
    fit_counts: dict

    @property
    def parameter_bytes(self):
        """Numeric parameter payload of both fitted branches together (float64)."""
        return (self.targets.nbytes + 8 * len(self.reliability)
                + sum(a.nbytes for r in self.responses
                      for a in (r.intercept, r.center, r.centered_anchors, r.dual)))


def fit(enroll, returns, fractions, target_ratios):
    """Fit on donors only. Visits are averaged per person and target in shared fits.

    For each donor obtain target and endpoint estimates from all *other* donors.
    Choose one bounded weight per baseline by least squares on unnormalized
    prediction vectors. Each person has equal total mass across their eligible
    visit-target cells. Zero residual energy or absent training support gives
    zero weight and is distinguishable in fit_counts. Final scoring uses cosine.
    """
    views, _, anchors = _gallery(enroll)
    targets = _targets(target_ratios)
    returns = np.asarray(returns, dtype=np.float64)
    fractions = np.asarray(fractions, dtype=np.float64)
    n, _, d = views.shape
    k = len(targets)
    if (n < 2 or returns.ndim != 4 or returns.shape[:1] != (n,)
            or returns.shape[2:] != (k, d) or fractions.shape != returns.shape[:-1]):
        raise ValueError("training requires at least two rows and matching visit/target axes")
    side = (targets > 0).astype(int)
    observed = _unit(returns)
    observed[~_interior(fractions)] = np.nan
    available = np.isfinite(observed).all(axis=-1)
    counts = available.sum(axis=1)[..., None]
    avg = np.divide(np.nansum(observed, axis=1), counts, out=np.full((n, k, d), np.nan),
                    where=counts > 0)
    changes = np.concatenate([avg, views[:, [0, 2]]], axis=1) - views[:, 1, None]

    numerator, energy = np.zeros(2), np.zeros(2)
    people, cells = np.zeros(2, dtype=int), np.zeros(2, dtype=int)
    for i in range(n):
        if not np.isfinite(anchors[i]).all() or not available[i].any():
            continue
        other = np.arange(n) != i
        fitted = _fit_responses(anchors[other], changes[other])
        response = _apply_responses(fitted, anchors[i:i+1])
        base, residual, _ = _terms(views[i:i+1], response, side)
        t = np.where(_interior(fractions[i]), fractions[i], np.nan)
        personal = t[None, ..., None] * residual
        error = observed[i] - base
        cross = np.sum(personal * error, axis=-1)
        square = np.sum(personal * personal, axis=-1)
        for j in range(2):
            valid = np.isfinite(cross[j]) & np.isfinite(square[j])
            if valid.any():
                numerator[j] += cross[j][valid].mean()
                energy[j] += square[j][valid].mean()
                people[j] += 1
                cells[j] += valid.sum()

    weight = np.clip(np.divide(numerator, energy, out=np.zeros(2), where=energy > 0), 0, 1)
    fit_counts = {
        "complete_galleries": int(np.isfinite(anchors).all(axis=1).sum()),
        "response_people_target_then_endpoints": np.isfinite(changes).all(axis=-1).sum(axis=0).tolist(),
        "reliability_people": dict(zip(BASELINES, people.tolist())),
        "reliability_cells": dict(zip(BASELINES, cells.tolist())),
        "reliability_residual_energy": dict(zip(BASELINES, energy.tolist())),
    }
    return Model(targets.copy(), _fit_responses(anchors, changes),
                 dict(zip(BASELINES, weight.tolist())), fit_counts)


def predict(model, enroll, fractions, target_ratios, donor_index):
    """Finalize predictions without target embeddings or target identities.

    donor_index indexes the enrollment array and must identify a different row
    for each recipient, or -1 for unavailable. The caller ensures distinct
    identities and assigns donors before scoring. A requires only the gallery.
    Other outputs require the target to be inside the correct gallery bracket.
    Ties in nearest-view distance choose frontal. Invalid outputs contain NaN.
    """
    views, mean, anchors = _gallery(enroll)
    targets = _targets(target_ratios)
    if not np.array_equal(targets, model.targets):
        raise ValueError("target order/nominal ratios differ from the trained model")
    n, _, d = views.shape
    if 2 * d != model.responses[0].center.size:
        raise ValueError("feature dimension differs from the trained model")
    f = np.asarray(fractions, dtype=np.float64)
    if f.ndim < 2 or f.shape[0] != n or f.shape[-1] != len(targets):
        raise ValueError("fractions requires gallery as first and target as last axis")
    donors = np.asarray(donor_index)
    if (donors.shape != (n,) or donors.dtype.kind not in "iu" or (donors < -1).any()
            or (donors >= n).any() or (donors == np.arange(n)).any()):
        raise ValueError("choose another enrollment row per person or -1 for unavailable")
    side = (targets > 0).astype(int)
    valid = _interior(f)
    f = np.where(valid, f, np.nan)[..., None]
    output_shape = f.shape[:-1] + (d,)

    def expand(slot_vectors):
        return slot_vectors.reshape((n,) + (1,) * (f.ndim - 3) + slot_vectors.shape[1:])

    front = expand(views[:, 1, None])
    endpoint = expand(views[:, 2 * side])
    results = {
        "A": np.broadcast_to(expand(mean[:, None]), output_shape),
        "B": np.where(valid[..., None], np.where(f > .5, endpoint, front), np.nan),
        "C": np.where(valid[..., None], _unit(front + endpoint), np.nan),
        "D": _unit(front + f * (endpoint - front)),
    }
    response = _apply_responses(model.responses, anchors)
    bases, residuals, swapped = _terms(views, response, side)
    for j, name in enumerate(BASELINES):
        base = expand(bases[j])
        personal = f * expand(residuals[j])
        w = model.reliability[name]
        donor = residuals[j, np.maximum(0, donors)].copy()
        donor[donors < 0] = np.nan
        results["E_" + name] = np.where(valid[..., None], _unit(base), np.nan)
        results["F_" + name] = _unit(base + w * personal)
        results["full_" + name] = _unit(base + personal)
        results["donor_" + name] = _unit(base + w * f * expand(donor))
        results["swap_" + name] = _unit(base + w * f * expand(swapped[j]))
    return results
