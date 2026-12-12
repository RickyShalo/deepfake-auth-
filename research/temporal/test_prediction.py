import unittest

import numpy as np

from research.temporal import prediction as pred


class ForecastChecks(unittest.TestCase):
    def test_polynomial_and_missing_time(self):
        x = np.array([1., 2., 4., 8.])
        self.assertEqual(pred.forecast(x, 1, "persistence"), 8.)
        self.assertEqual(pred.forecast(x, 3, "velocity"), 20.)
        self.assertAlmostEqual(pred.forecast(x, 1, "trend"), -.5 * x[0] + .5 * x[2] + x[3])
        self.assertAlmostEqual(pred.forecast(np.arange(4.) ** 2, 6, "acceleration"), 81.)
        self.assertAlmostEqual(pred.forecast([1., 3., np.nan, np.nan], 3, "velocity"), 13.)
        self.assertTrue(np.isnan(pred.forecast([1., 3., np.nan, np.nan], 3, "trend")))
        self.assertTrue(np.isnan(pred.forecast([], 1, "persistence")))
        np.testing.assert_allclose(pred.forecast(np.array([x, 2*x]).T, 1, "trend"), [9.5, 19.])

    def test_record_then_reveal_prefix_invariance(self):
        rng = np.random.default_rng(54)
        y = rng.normal(size=22)
        y[3:5] = np.nan
        radii = rng.uniform(size=(4, 3))
        actual = pred.issue(y, radii)
        for i in (3, 4, 5, 18):
            other = y.copy()
            other[i+1:] = 1e9
            future_changed = pred.issue(other, radii)
            for field in actual:
                np.testing.assert_allclose(actual[field][:i+1], future_changed[field][:i+1], equal_nan=True)
            online = pred.issue(y[:i+1], radii)
            np.testing.assert_allclose(actual["centers"][i], online["centers"][-1], equal_nan=True)
            for m, method in enumerate(pred.METHODS):
                for k, h in enumerate(pred.HORIZONS):
                    np.testing.assert_allclose(actual["centers"][i, m, k],
                                               pred.forecast(y[:i+1], h, method), equal_nan=True)
        self.assertGreater(actual["widths"][4, 0, 0], actual["widths"][5, 0, 0])
        scores = pred.compare(y, actual)
        self.assertFalse(scores["available"][3, 0])
        self.assertTrue(np.isfinite(actual["centers"][3, 0, 0]))
        self.assertTrue(np.isnan(scores["errors"][3, 0, 0]))

    def test_mask_withholds_measurement_until_reappearance(self):
        y = np.arange(20, dtype=float)
        y[6:10] = np.nan
        led = pred.issue(y, np.ones((4, 3)))
        res = pred.compare(y, led)
        self.assertTrue(np.isnan(led["centers"][9]).all())
        self.assertTrue(np.isnan(res["errors"][5:9, :, 0]).all())
        self.assertEqual(led["centers"][10, 0, 0], 10.)
        self.assertTrue(np.isnan(led["centers"][10, 1:]).all())
        self.assertEqual(led["centers"][11, 1, 0], 12.)

    def test_prediction_interval_weights_people(self):
        x = np.r_[np.zeros(100), 10.]
        p = np.r_[np.ones(100), 2]
        self.assertEqual(pred.quantile(x, p, .90), 10.)
        # Perturbing every held-out subject residual cannot alter its training radius.
        table = dict(errors=np.tile(x[:, None, None], (1, 4, 3)), ages=np.zeros(len(x)))
        before = pred.calibrate(table, p, p != 2)
        table["errors"][-1] = 1e9
        np.testing.assert_array_equal(before, pred.calibrate(table, p, p != 2))

    def test_centroid_decomposition_and_derived_forecast(self):
        t = np.arange(80)
        p = np.arange(10, dtype=float).reshape(5, 2)
        points = p + t[:, None, None] * np.array([1., 2.])
        inputs = [(0, 0, dict(times=t*.08, points=points, yaw=t, confidence=np.ones(80)))]
        tables, people, slots = pred.run_role(inputs)
        table = tables["points"]
        diagnostic = pred.shape_decomposition(inputs, table, people, slots)
        baseline = diagnostic["1"]["persistence"]
        self.assertAlmostEqual(baseline["centroid"]["mean"], 5.)
        self.assertAlmostEqual(baseline["relative"]["mean"], 0.)
        alternative = pred.centroid_alternative(inputs, table, people, slots)
        for row in alternative.values():
            self.assertAlmostEqual(row["common"]["mean"], 0.)

    def test_feedback_schedule_budget_and_target_isolation(self):
        y = np.arange(80, dtype=float)
        y[4] = np.nan
        conf = np.ones(80)
        out = pred.feedback_clip(y, conf, 0, 10., .95)
        arm, _ = out[0]
        for pred_value, slot, used, latest in arm:
            self.assertEqual(pred_value, 9.)
            self.assertEqual(used, slot not in (0, 1))
            self.assertEqual(latest, 3 + (slot if used else 0))
        other = y.copy()
        other[9::10] = -1e5
        changed = pred.feedback_clip(other, conf, 0, 10., .95)
        np.testing.assert_allclose([r[0] for r in out], [r[0] for r in changed])
        history = np.array([0., 1., 2., 10.])
        choices = pred.alarm_choices(history, conf[:4], 1, 2., .95)
        self.assertEqual(choices["surprise"], 1)
        self.assertEqual(choices["quality"], 5)
        for slot in choices.values():
            visits = []
            pred.feedback_read(history, slot, lambda i: visits.append(i) or np.nan)
            self.assertEqual(visits, [slot] if slot else [])

    def test_permutation_preserves_slot_availability_and_frame_geometry(self):
        yaw = np.arange(80, dtype=float)
        yaw[7::8] = np.nan
        points = np.broadcast_to(yaw[:, None, None], (80, 5, 2))
        control = pred.ordered_clip(dict(yaw=yaw, points=points), 12)
        np.testing.assert_array_equal(np.isnan(yaw), np.isnan(control["yaw"]))
        np.testing.assert_array_equal(control["yaw"], control["points"][:, 4, 1])
        np.testing.assert_array_equal(np.sort(control["yaw"]), np.sort(yaw))
        self.assertTrue(np.any(control["yaw"][:7] != yaw[:7]))


if __name__ == "__main__":
    unittest.main()
