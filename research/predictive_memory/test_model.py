"""Fabricated controls only. Includes a feature-space replay of both nested fits."""

import unittest
from dataclasses import replace

import numpy as np

from research.predictive_memory.model import METHODS, fit, predict


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def synthetic():
    rng = np.random.default_rng(2804)
    n, k, d = 8, 4, 12
    center = unit(rng.normal(size=(n, d)))
    side_vectors = rng.normal(size=(n, 2, d))
    endpoints = unit(center[:, None] + .25 * side_vectors)
    enroll = np.stack([endpoints[:, 0], center, endpoints[:, 1]], axis=1)
    t = np.array([-.75, -.25, .25, .75])
    side = np.where(t > 0, 2, 0)
    f = abs(t) + rng.uniform(-.1, .1, (n, 2, k))
    expected = center[:, None, None] + f[..., None] * (enroll[:, side] - center[:, None])[:, None]
    returns = unit(expected + rng.normal(scale=.02, size=expected.shape))
    return enroll, returns, f, t


def reference_fit(enroll, returns, fractions, target, held, ridge):
    """Independent primal normal equations on every other person's available rows."""
    donors = [i for i in range(len(enroll)) if i != held and np.isfinite(enroll[i]).all()]
    y, x = [], []
    for i in donors:
        gallery = enroll[i]
        if target < 0:
            change = gallery[0 if target == -2 else 2] - gallery[1]
        else:
            valid = ((fractions[i, :, target] > 0) & (fractions[i, :, target] < 1)
                     & np.isfinite(returns[i, :, target]).all(axis=1))
            if not valid.any():
                continue
            change = returns[i, valid, target].mean(axis=0) - gallery[1]
        y.append(change)
        x.append(np.r_[gallery[1], unit(gallery.mean(axis=0))] / np.sqrt(2))
    if not y:
        return np.full(enroll.shape[-1], np.nan)
    ym = np.mean(y, axis=0)
    if not ridge:
        return ym
    xm = np.mean(x, axis=0)
    dx = np.asarray(x) - xm
    coeff = np.linalg.solve(dx.T @ dx + np.eye(dx.shape[1]), dx.T @ (np.asarray(y) - ym))
    held_x = np.r_[enroll[held, 1], unit(enroll[held].mean(axis=0))] / np.sqrt(2)
    return ym + (held_x - xm) @ coeff


class PredictiveModelTests(unittest.TestCase):
    def setUp(self):
        self.enroll, self.returns, self.f, self.t = synthetic()
        self.donors = np.roll(np.arange(len(self.enroll)), 1)
        self.model = fit(self.enroll, self.returns, self.f, self.t)

    def test_geometric_controls_and_normalization(self):
        fractions = np.tile([.5, .25, .25, .75], (len(self.enroll), 1))
        out = predict(self.model, self.enroll, fractions, self.t, self.donors)
        self.assertEqual(set(out), set(METHODS))
        np.testing.assert_allclose(out["A"][:, 1], unit(self.enroll.mean(axis=1)))
        np.testing.assert_allclose(out["B"][:, 0], self.enroll[:, 1])
        np.testing.assert_allclose(out["B"][:, 3], self.enroll[:, 2])
        for k, target in enumerate(self.t):
            front, end = self.enroll[:, 1], self.enroll[:, 0 if target < 0 else 2]
            f = fractions[:, k, None]
            np.testing.assert_allclose(out["D"][:, k], unit((1-f)*front + f*end))
            np.testing.assert_allclose(out["C"][:, k], unit(front+end))
        np.testing.assert_allclose(out["C"][:, 0], out["D"][:, 0])
        for p in out.values():
            np.testing.assert_allclose(np.linalg.norm(p, axis=-1), 1.)
        scaled = predict(self.model, 7 * self.enroll, fractions, self.t, self.donors)
        for method in METHODS:
            np.testing.assert_allclose(out[method], scaled[method], atol=1e-14)

    def test_crossfit_reliability_against_explicit_primal_equations(self):
        en, obs, f, t = self.enroll.copy(), self.returns.copy(), self.f.copy(), self.t
        en[0, 0] = np.nan
        obs[1, :, 1] = np.nan
        f[2, 0, :] = 1.2
        model = fit(en, obs, f, t)
        for branch in ("mean", "ridge"):
            xy, xx, ncell = 0., 0., 0
            for i in range(1, len(en)):
                err, delta = [], []
                for k in range(len(t)):
                    side = 0 if t[k] < 0 else 2
                    mu = reference_fit(en, obs, f, k, i, branch == "ridge")
                    endpoint = reference_fit(en, obs, f, -2 if side == 0 else -1, i, branch == "ridge")
                    for v in range(f.shape[1]):
                        if not (0 < f[i, v, k] < 1 and np.isfinite(obs[i, v, k]).all()):
                            continue
                        err.append(obs[i, v, k] - en[i, 1] - mu)
                        delta.append(f[i, v, k] * (en[i, side] - en[i, 1] - endpoint))
                ncell += len(delta)
                xy += np.sum(np.array(err) * delta) / len(err)
                xx += np.sum(np.square(delta)) / len(err)
            self.assertAlmostEqual(model.reliability[branch], np.clip(xy/xx, 0, 1), places=12)
            self.assertAlmostEqual(model.fit_counts["reliability_residual_energy"][branch], xx)
            self.assertEqual(model.fit_counts["reliability_people"][branch], len(en)-1)
            self.assertEqual(model.fit_counts["reliability_cells"][branch], ncell)

    def test_controls_use_recipient_base_and_correct_donor_or_side(self):
        ntrain = 5
        model = fit(self.enroll[:ntrain], self.returns[:ntrain], self.f[:ntrain], self.t)
        fixed = replace(model, reliability={"mean": .34, "ridge": .62})
        en = self.enroll[ntrain:]
        f = self.f[ntrain:, 0]
        donors = np.array([1, 2, 0])
        out = predict(fixed, en, f, self.t, donors)
        for i in range(len(en)):
            for k, target in enumerate(self.t):
                side = 0 if target < 0 else 2
                opposite = 2 - side
                for branch, b in fixed.reliability.items():
                    def expected_change(person, slot):
                        # Append just the query gallery, never its target observations.
                        galleries = np.concatenate([self.enroll[:ntrain], en[person:person+1]])
                        return reference_fit(galleries, self.returns[:ntrain], self.f[:ntrain],
                                             slot, ntrain, branch == "ridge")

                    def actual_residual(person, endpoint):
                        fit_slot = -2 if endpoint == 0 else -1
                        return en[person, endpoint] - en[person, 1] - expected_change(person, fit_slot)

                    base = en[i, 1] + expected_change(i, k)
                    own = actual_residual(i, side)
                    for key, step in {"E": 0, "F": b*own, "full": own,
                                      "donor": b*actual_residual(donors[i], side),
                                      "swap": b*actual_residual(i, opposite)}.items():
                        np.testing.assert_allclose(out[key+"_"+branch][i, k],
                                                   unit(base + f[i, k]*step), atol=1e-13)

    def test_zero_and_full_equivalences(self):
        for weight, control in [(0., "E"), (1., "full")]:
            m = replace(self.model, reliability={"mean": weight, "ridge": weight})
            out = predict(m, self.enroll, self.f, self.t, self.donors)
            for name in m.reliability:
                np.testing.assert_allclose(out["F_"+name], out[control+"_"+name])
                if weight == 0:
                    for prefix in ("donor", "swap"):
                        np.testing.assert_allclose(out["F_"+name], out[prefix+"_"+name])

    def test_full_residual_reduces_to_direct_interpolation_under_linear_common_change(self):
        # No change in training. Both fitted response maps are identically zero.
        en = np.repeat(np.eye(4)[:3, None, :], 3, axis=1)
        targets = np.array([1/3, -2/3])
        f = np.broadcast_to(abs(targets), (3, 2, 2))
        obs = np.broadcast_to(en[:, 1, None, None], (3, 2, 2, 4))
        model = fit(en, obs, f, targets)
        self.assertEqual(model.reliability, {"mean": 0., "ridge": 0.})
        self.assertEqual(model.fit_counts["reliability_people"]["mean"], 3)
        self.assertEqual(model.fit_counts["reliability_residual_energy"]["mean"], 0.)
        # On different query galleries with real (fabricated) turns, the full
        # personal term gives exactly the normalized direct interpolation.
        query = unit(np.random.default_rng(5).normal(size=(3, 3, 4)))
        out = predict(model, query, f, targets, np.array([1, 2, 0]))
        for name in model.reliability:
            np.testing.assert_allclose(out["full_"+name], out["D"], atol=1e-14)

    def test_posthoc_continuous_calibration_and_decomposition(self):
        from research.predictive_memory import continuous, study
        en, y, f, t = self.enroll, self.returns, self.f, self.t

        def inputs(gallery, frac):
            return dict(enroll=gallery, reference_pose=np.tile([-1., 0., 1.], (len(gallery), 1)),
                        query_pose=frac * np.sign(t))
        split = 5
        training = inputs(en[:split], f[:split])
        held = inputs(en[split:], f[split:])
        fitted, w, support = continuous.train(training, y[:split])
        # Replay the leave-one-donor-out scalar fit with independently solved primal endpoint maps.
        for j, ridge in enumerate((False, True)):
            numerator = denominator = 0.
            for i in range(split):
                correct, expected = [], []
                for k, side in enumerate([0, 0, 2, 2]):
                    predicted = reference_fit(en[:split], y[:split], f[:split],
                                              -2 if side == 0 else -1, i, ridge)
                    for v in range(2):
                        z = f[i, v, k]
                        correct.append(z*(en[i, side]-en[i, 1]-predicted))
                        expected.append(y[i, v, k]-en[i, 1]-z*predicted)
                numerator += np.sum(np.array(correct)*expected)/len(correct)
                denominator += np.sum(np.square(correct))/len(correct)
            self.assertAlmostEqual(w[j], np.clip(numerator/denominator, 0., 1.))
            self.assertAlmostEqual(support["residual_energy"][j], denominator)
        old_model = fit(en[:split], y[:split], f[:split], t)
        old, _ = study.forecasts(old_model, held)
        pred, checks = continuous.forecast(fitted, w, held, old)
        for name in ("mean", "ridge"):
            self.assertLess(max(checks[name].values()), 1e-12)
            np.testing.assert_allclose(pred["full_"+name], pred["D"], atol=1e-14)

    def test_missingness_and_arbitrary_query_axes(self):
        en = self.enroll.copy()
        en[0, 0] = 0
        donor = self.donors.copy()
        donor[3] = -1
        f = np.repeat(self.f[:, None], 3, axis=1)
        f[2, :, 0, 0] = np.nan
        f[2, :, 0, 1:4] = [0, 1, 1.1]
        out = predict(self.model, en, f, self.t, donor)
        for key, p in out.items():
            self.assertEqual(p.shape, f.shape + (en.shape[-1],))
            self.assertTrue(np.isnan(p[0]).all())
            if key == "A":
                self.assertTrue(np.isfinite(p[2]).all())
            else:
                self.assertTrue(np.isnan(p[2, :, 0]).all())
            if key.startswith("donor"):
                self.assertTrue(np.isnan(p[[1, 3]]).all())
            else:
                self.assertTrue(np.isfinite(p[[1, 3]]).all())

    def test_invalid_inputs_and_missing_training_targets(self):
        for donor in [np.arange(len(self.enroll)), self.donors+20, self.donors.astype(float)]:
            with self.assertRaises(ValueError):
                predict(self.model, self.enroll, self.f, self.t, donor)
        with self.assertRaises(ValueError):
            predict(self.model, self.enroll, self.f, self.t[::-1], self.donors)
        en, obs, f = self.enroll[:3], self.returns[:3].copy(), self.f[:3]
        obs[:, :, 0] = np.nan
        m = fit(en, obs, f, self.t)
        self.assertEqual(m.fit_counts["response_people_target_then_endpoints"], [0, 3, 3, 3, 3, 3])
        out = predict(m, en, f, self.t, np.array([1, 2, 0]))
        self.assertTrue(np.isnan(out["E_mean"][:, :, 0]).all())
        self.assertTrue(np.isfinite(out["D"]).all())
        self.assertTrue(np.isfinite(out["F_ridge"][:, :, 1:]).all())


if __name__ == "__main__":
    unittest.main()
