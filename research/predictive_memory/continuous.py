"""Post-hoc development diagnostic of continuous shared versus personal endpoint slopes.

Run `python -m research.predictive_memory.continuous predict`, then `score`.
Requires the verified, sealed original development run. A replay can specify
a fresh --run name. Only aggregate results leave the ignored private directory.
"""

import argparse
import os

import numpy as np

from . import metrics, model, study


SIDE = (study.RATIOS > 0).astype(int)
SOURCE_RUN = study.PRIVATE_ROOT / "development-v1"
CODE = (*study.FILES, "research/predictive_memory/continuous.py")
ARMS = ("D", "E_mean", "F_mean", "full_mean", "E_ridge", "F_ridge", "full_ridge",
        "original_full_mean", "original_full_ridge")


def training_arrays(inputs, observed):
    views, _, anchors = model._gallery(inputs["enroll"])
    f = study.own(study.fractions(inputs["reference_pose"], inputs["query_pose"])).astype(float)
    f = np.where(model._interior(f), f, np.nan)
    y = study.normalize(observed)
    y[~np.isfinite(f)] = np.nan
    endpoints = views[:, [0, 2]] - views[:, 1, None]
    return views, anchors, f, y, endpoints


def continuous_terms(views, f, endpoints, response):
    """Original-coordinate vectors before final unit normalization."""
    expected = response[:, :, None, SIDE]
    front = views[:, 1, None, None]
    actual = endpoints[:, None, SIDE]
    base = front + f[..., None] * expected
    residual = f[..., None] * (actual - expected)
    return base, residual


def train(inputs, observed):
    views, anchors, f, y, endpoints = training_arrays(inputs, observed)
    numer, denom = np.zeros(2), np.zeros(2)
    people, cells = np.zeros(2, int), np.zeros(2, int)
    for i in range(len(views)):
        held = slice(i, i+1)
        other = np.arange(len(views)) != i
        fitted = model._fit_responses(anchors[other], endpoints[other])
        endpoint = model._apply_responses(fitted, anchors[held])
        base, residual = continuous_terms(views[held], f[held], endpoints[held], endpoint)
        dots = np.sum(residual * (y[held] - base), axis=-1)
        squares = np.sum(residual * residual, axis=-1)
        for j in range(2):
            eligible = np.isfinite(dots[j]) & np.isfinite(squares[j])
            if eligible.any():
                numer[j] += dots[j][eligible].mean()
                denom[j] += squares[j][eligible].mean()
                people[j] += 1
                cells[j] += eligible.sum()
    w = np.clip(np.divide(numer, denom, out=np.zeros(2), where=denom > 0), 0, 1)

    # Only the algebra check uses the historic target-specific shared fits.
    target_changes = metrics.mean(y, axis=1) - views[:, 1, None]
    response = model._fit_responses(anchors, np.concatenate([target_changes, endpoints], axis=1))
    return response, w, dict(people=people.tolist(), cells=cells.tolist(),
                             residual_energy=denom.tolist())


def forecast(fitted, weights, inputs, historic):
    views, _, anchors = model._gallery(inputs["enroll"])
    f = study.own(study.fractions(inputs["reference_pose"], inputs["query_pose"])).astype(float)
    f = np.where(model._interior(f), f, np.nan)
    change = model._apply_responses(fitted, anchors)
    endpoints = views[:, [0, 2]] - views[:, 1, None]
    base, residual = continuous_terms(views, f, endpoints, change[:, :, -2:])
    direct = views[:, 1, None, None] + f[..., None] * endpoints[:, None, SIDE]
    result = {"D": study.normalize(direct)}
    common = np.logical_and.reduce([np.isfinite(study.own(historic[m])).all(axis=-1)
                                    for m in model.METHODS])
    errors = {}
    for j, name in enumerate(model.BASELINES):
        full = base[j] + residual[j]
        result["E_"+name] = study.normalize(base[j])
        result["F_"+name] = study.normalize(base[j] + weights[j] * residual[j])
        result["full_"+name] = study.normalize(full)
        # Inside the normalization, nominal-target full minus D depends only
        # on the two fitted shared terms and the measured angular fraction.
        mismatch = change[j, :, None, :-2] - f[..., None]*change[j, :, None, -2:][:, :, SIDE]
        old_full = views[:, 1, None, None] + change[j, :, None, :-2] + residual[j]
        result["mismatch_norm_"+name] = np.linalg.norm(mismatch, axis=-1)
        result["original_full_"+name] = study.normalize(old_full)
        reference = study.own(historic["full_"+name])
        checks = {"raw_continuous_full_vs_direct": full - direct,
                  "raw_historical_full_minus_D_minus_mismatch": old_full - direct - mismatch,
                  "normalized_historical_full_vs_sealed_prediction":
                      result["original_full_"+name] - reference,
                  "D_plus_mismatch_normalized_vs_sealed_prediction":
                      study.normalize(direct + mismatch) - reference}
        errors[name] = {}
        for label, delta in checks.items():
            observed = delta[common]
            if not observed.size or not np.isfinite(observed).all():
                raise ValueError("historical predictor support mismatch")
            maximum = float(np.max(np.abs(observed)))
            if maximum > 1e-12:
                raise ArithmeticError(f"algebraic control disagrees: {label} {maximum}")
            errors[name][label] = maximum
    for name in result:
        mask = common if name.startswith("mismatch") else common[..., None]
        result[name] = np.where(mask, result[name], np.nan)
    return result, errors


def seal(work):
    original = study.read_json(SOURCE_RUN / "predictions.json")
    published = study.read_json(study.ROOT / "results/predictive-memory/development.json")
    source = study.read_json(SOURCE_RUN / "source.json")
    if (original != published["prediction_lock"] or source["development_source_sha256"] !=
            study.read_json(study.ORIGINAL_LOCK)["observations_sha256"]):
        raise ValueError("requires the original sealed development run")
    study.check_files(study.ROOT, original["code"])
    study.check_files(SOURCE_RUN, {"source.json": original["source_receipt_sha256"]})
    files, folds = {}, []
    for i in range(3):
        donor = (i+1) % 3
        x = study.load_asset(SOURCE_RUN, source["files"], f"inputs{donor}.npz")
        y = study.load_asset(SOURCE_RUN, source["files"], f"observed{donor}.npz")["target"]
        fitted, w, support = train(x, y)
        held = study.load_asset(SOURCE_RUN, source["files"], f"inputs{i}.npz")
        sealed = study.load_asset(SOURCE_RUN, original["files"], f"held{i}.npz")
        forecasts, checks = forecast(fitted, w, held, sealed)
        name = f"pred{i}.npz"
        np.savez_compressed(work / name, **forecasts)
        files[name] = study.digest(work / name)
        folds.append(dict(train=donor, held=i, weight_mean_ridge=w.tolist(),
                          training_support=support, reconstruction_max_abs_error=checks))
    study.write_json(work / "predictions.json", dict(
        code={k: study.digest(study.ROOT / k) for k in CODE},
        original_source=original["source_receipt_sha256"],
        original_predictions=study.digest(SOURCE_RUN / "predictions.json"), files=files, folds=folds))


def score(work):
    lock = study.read_json(work / "predictions.json")
    study.check_files(study.ROOT, lock["code"])
    study.check_files(work, lock["files"])
    study.check_files(SOURCE_RUN, {"source.json": lock["original_source"],
                                   "predictions.json": lock["original_predictions"]})
    source = study.read_json(SOURCE_RUN / "source.json")
    blocks, geometry_blocks, sizes = [], [], []
    for i in range(3):
        pred = study.load_asset(work, lock["files"], f"pred{i}.npz")
        y = study.normalize(study.load_asset(SOURCE_RUN, source["files"], f"observed{i}.npz")["target"])
        blocks.append({k: 1-np.sum(pred[k]*y, axis=-1) for k in ARMS})
        geometry_blocks.append({tag: np.where(np.isfinite(blocks[-1]["D"]),
                                              pred["mismatch_norm_"+tag], np.nan)
                                for tag in model.BASELINES})
        sizes.append(len(y))
    weights, _ = metrics.stratified_weights(sizes)
    losses = {k: np.concatenate([b[k] for b in blocks]) for k in ARMS}
    for v in losses.values():
        np.testing.assert_array_equal(np.isfinite(v), np.isfinite(losses["D"]))

    def summary(cells):
        return metrics.person_estimate(metrics.mean(cells, axis=(1, 2)), weights)

    paired = {}
    for branch in model.BASELINES:
        for a, b in [("F_"+branch, "E_"+branch), ("F_"+branch, "D"), ("full_"+branch, "D"),
                     ("original_full_"+branch, "D"), ("F_"+branch, "full_"+branch)]:
            delta = losses[a] - losses[b]
            per_person = metrics.mean(delta, axis=(1, 2))
            tol = 1e-12  # classify algebraically equal predictions as ties
            counts = [int((per_person < -tol).sum()), int((abs(per_person) <= tol).sum()),
                      int((per_person > tol).sum())]
            paired[a+"_minus_"+b] = dict(**summary(delta), improved_tied_regressed=counts)
    return dict(
        scope="Post-hoc owner prediction on the previously observed development cohort; no threshold fitting.",
        support=dict(people=int(np.isfinite(losses["D"]).any(axis=(1, 2)).sum()),
                     scored_cells=int(np.isfinite(losses["D"]).sum()), scheduled_cells=losses["D"].size),
        methods={k: summary(v) for k, v in losses.items()}, paired=paired,
        mean_length_shared_target_minus_fraction_times_shared_endpoint={
            tag: summary(np.concatenate([g[tag] for g in geometry_blocks])) for tag in model.BASELINES},
        prediction_lock=lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["predict", "score"])
    parser.add_argument("--run", default="continuous-v1")
    args = parser.parse_args()
    if not args.run or not all(c.isalnum() or c in "-_" for c in args.run):
        parser.error("use a simple private run name")
    os.umask(0o077)
    work = study.PRIVATE_ROOT / args.run
    if args.stage == "predict":
        work.mkdir(parents=True, exist_ok=False, mode=0o700)
        seal(work)
    else:
        if (work / "aggregate.json").exists():
            parser.error("score already recorded; use a fresh run for independent replay")
        study.write_json(work / "aggregate.json", score(work))
    print(f"{args.stage} completed in {work}")


if __name__ == "__main__":
    main()
