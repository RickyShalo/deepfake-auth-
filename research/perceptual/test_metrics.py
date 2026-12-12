"""Fabricated score controls only. No biometric data or model is needed here."""
import unittest
from dataclasses import replace

import numpy as np

from research.perceptual.metrics import (
    Claim, FIXED, _Panel, _ranking, _resampled_rate, calibrate, decisions, stability, summarize,
)


def grid(people=3):
    return [Claim(f"p{i}", str(i), str(j), "s1", "ordinary",
                  .8 if i == j else .2, .8 if i == j else .2)
            for i in range(people) for j in range(people)]


class MetricsTest(unittest.TestCase):
    def test_inclusive_calibration_ties_and_shift_only_control(self):
        claims = grid(11)
        for i, val in ((1, .97), (2, .96), (3, .96)):
            claims[i] = replace(claims[i], a=val, b=val)
        claims = [replace(c, b=c.a + .01) for c in claims]
        cut = calibrate(claims)
        self.assertEqual(cut["A"], np.nextafter(.96, np.inf))
        report = summarize(claims, cut, replicates=20)
        summary = report["strata"]["all"]
        self.assertEqual(summary["A"]["calibrated"]["fmr"]["conditional"], 1 / 110)
        self.assertEqual(summary["A"]["calibrated"]["fmr"]["distinct_false_match_probe_people"], 1)
        self.assertEqual(summary["B"]["calibrated"]["fmr"]["distinct_false_match_gallery_people"], 1)
        self.assertEqual(summary["A"]["roc_auc"], summary["B"]["roc_auc"])
        self.assertEqual(summary["A"]["eer"], summary["B"]["eer"])
        self.assertAlmostEqual(summary["paired_cosine_change"]["genuine"]["mean"], .01)
        self.assertTrue(all(row["accept_A"] == row["accept_B"] for row in decisions(claims, cut)
                            if row["rule"] == "calibrated"))

    def test_localization_failures_and_fixed_boundary(self):
        claims = grid()
        claims[0] = replace(claims[0], a=None, b=None)
        claims[1] = replace(claims[1], a=.60, b=.59)
        claims[4] = replace(claims[4], a=.59, b=.60)
        result = summarize(claims, FIXED, replicates=64)
        data = result["strata"]["ordinary"]
        self.assertEqual(data["A"]["fixed"]["fnmr"]["conditional"], .5)
        self.assertEqual(data["A"]["fixed"]["fnmr"]["operational"], 2 / 3)
        self.assertEqual(data["B"]["fixed"]["fnmr"]["operational"], 1 / 3)
        self.assertEqual(data["A"]["fixed"]["fmr"]["conditional"], 1 / 6)
        self.assertEqual(data["paired_decisions"]["fixed"]["different_person"]["repaired"], 1)
        self.assertEqual(data["paired_decisions"]["fixed"]["genuine"]["repaired"], 1)
        self.assertEqual(data["paired_decisions"]["fixed"]["genuine"]["unchanged_error"], 1)
        intervals = result["paired_intervals"]["fixed"]
        self.assertAlmostEqual(intervals["ordinary_operational_fnmr_delta"]["estimate"], -1 / 3)
        self.assertTrue(intervals["ordinary_operational_fnmr_delta"]["valid_replicates"] > 0)
        self.assertIsNone(intervals["changed_operational_fnmr_delta"]["estimate"])
        self.assertIsNone(intervals["changed_operational_fnmr_delta"]["ci95"])
        self.assertEqual(result, summarize(claims, FIXED, replicates=64))

    def test_session_and_condition_weighting(self):
        claims = grid(2)
        # Person 0 gets three extra probe attempts in a second ordinary session,
        # one directional-light probe, and a lamp-off probe in a separate stratum.
        for probe_id, sess, cond, genuine in (("x", "s2", "ordinary", .4),
                                              ("y", "s2", "ordinary", .4),
                                              ("z", "s2", "ordinary", .4),
                                              ("d", "s3", "directional", .1),
                                              ("l", "s4", "lamp_off", .9)):
            claims.extend(Claim(probe_id, "0", str(j), sess, cond, s, s)
                          for j, s in enumerate((genuine, .2)))
        s = summarize(claims, FIXED, replicates=0)["strata"]
        self.assertAlmostEqual(s["ordinary"]["A"]["genuine"]["mean"], ((.8 + .4) / 2 + .8) / 2)
        self.assertAlmostEqual(s["all"]["A"]["genuine"]["mean"], ((.6 + .1 + .9) / 3 + .8) / 2)
        self.assertEqual(s["changed"]["A"]["genuine"]["mean"], .1)
        self.assertEqual(s["lamp_off"]["A"]["genuine"]["mean"], .9)
        self.assertIsNone(s["shadow"]["A"]["roc_auc"])

    def test_development_stability_matches_explicit_deleted_panels(self):
        claims = grid(5)
        # Make the worst impostor score incident on two distinct people.
        claims[1] = replace(claims[1], a=.97, b=.4)
        claims[2] = replace(claims[2], a=.96, b=.8)
        report = stability(claims)
        for arm in FIXED:
            cutoffs, rates = [], []
            for k in range(5):
                person = str(k)
                train = [c for c in claims if c.subject != person and c.gallery != person]
                cutoff = calibrate(train)[arm]
                test = [getattr(c, arm.lower()) for c in claims
                        if c.subject == person and c.gallery != person]
                cutoffs.append(cutoff)
                rates.append(np.mean(np.array(test) >= cutoff))
            self.assertEqual(report[arm]["defined_cutoffs"], 5)
            self.assertEqual(report[arm]["defined_probe_fmrs"], 5)
            for name, values in (("cutoff", cutoffs), ("heldout_probe_fmr", rates)):
                self.assertEqual(report[arm][name]["p025"], np.quantile(values, .025))
                self.assertEqual(report[arm][name]["mean"], np.mean(values))
        self.assertIsNone(stability(grid(2))["A"]["cutoff"])

    def test_dyadic_bootstrap_weights_both_endpoints_and_failures(self):
        claims = grid(3)
        claims[1] = replace(claims[1], a=.9, b=.4)  # person 0 accepts gallery 1 in A
        claims[3] = replace(claims[3], a=None)      # inverse directed claim has no A score
        p = _Panel(claims)
        weights = p.weights(["ordinary"])
        draws = np.array([[1, 1, 1], [2, 1, 0], [0, 1, 2], [0, 0, 3]], dtype=float)
        a = _resampled_rate(p, weights, False, p.scores["A"], .6, draws)
        np.testing.assert_allclose(a, [1 / 5, 1.0, 0.0, np.nan], equal_nan=True)
        b = _resampled_rate(p, weights, False, p.scores["B"], .6, draws)
        np.testing.assert_allclose(b, [0.0, 0.0, 0.0, np.nan], equal_nan=True)

    def test_auc_and_eer_give_half_credit_for_ties(self):
        scores = np.array([.6, .5, .5, .4])
        genuine = np.array([True, True, False, False])
        ranked = _ranking(scores, genuine, np.ones(4))
        self.assertEqual(ranked["roc_auc"], .875)
        self.assertEqual(ranked["eer"], .25)
        self.assertEqual(_ranking(np.ones(4), genuine, np.ones(4)),
                         dict(roc_auc=.5, eer=.5))

    def test_unavailable_and_invalid_inputs(self):
        missing = [replace(c, a=None, b=None) for c in grid()]
        with self.assertRaisesRegex(ValueError, "no scored development impostors"):
            calibrate(missing)
        s = summarize(missing, FIXED, replicates=0)["strata"]["all"]
        self.assertIsNone(s["A"]["roc_auc"])
        self.assertIsNone(s["A"]["fixed"]["fmr"]["conditional"])
        self.assertEqual(s["A"]["fixed"]["fmr"]["operational"], 0)
        self.assertEqual(s["A"]["fixed"]["fnmr"]["operational"], 1)
        for bad in (grid()[:-1], grid() + [grid()[0]], [replace(grid()[0], a=np.nan)]):
            with self.assertRaises(ValueError):
                calibrate(bad)


if __name__ == "__main__":
    unittest.main()
