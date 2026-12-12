"""Offline controls for signed image rotation, time sampling and nonidentifiability."""
import unittest

import numpy as np

from research.temporal.motion import adversarial_checks, attribute, control, measure_clip, register


class MotionTests(unittest.TestCase):
    def test_signed_registration_and_unobservable_support(self):
        reference = np.random.default_rng(3).normal(100, 25, 360)
        self.assertEqual(register(reference, np.roll(reference, -17)), -17.)
        self.assertTrue(np.isnan(register(reference, reference*0)))
        repeating = np.tile(reference[:12], 30)
        self.assertTrue(np.isnan(register(repeating, np.roll(repeating, 2))))

    def test_measured_fiducials_and_three_independent_layers(self):
        for name in ("head", "camera", "background", "simultaneous", "still", "insufficient"):
            with self.subTest(name=name):
                case = control(13, name)
                self.assertLess(np.linalg.norm(case["points"]-case["truth_points"], axis=2).max(), 1)
                out = measure_clip(case["rgb"], case["points"], stationary_reference=case["stationary_reference"])
                self.assertEqual(out["outcome"], "multiple_sources" if name == "simultaneous" else name)
                if case["stationary_reference"]:
                    np.testing.assert_allclose(out["head_relative"], case["head"], atol=3)
                    self.assertEqual(measure_clip(case["rgb"],case["points"])["outcome"], "insufficient")

    def test_identical_observations_and_distinct_worlds(self):
        head = control(2, "insufficient", "return")
        camera = control(2, "twin", "return")
        np.testing.assert_array_equal(head["rgb"], camera["rgb"])
        np.testing.assert_array_equal(head["points"], camera["points"])
        self.assertFalse(np.array_equal(head["head"], camera["head"]))

    def test_temporal_aliasing_and_dropped_measurement(self):
        case = control(8, "head", "brief")
        out = measure_clip(case["rgb"], case["points"], stationary_reference=True)
        for n,expected in ((2,"still"), (3,"still"), (5,"head")):
            i = np.linspace(0, 8, n, dtype=int)
            self.assertEqual(attribute(out["face"][i],out["platform"][i],out["panel"][i],True),expected)
        case["points"][3,0] = np.nan
        self.assertEqual(measure_clip(case["rgb"],case["points"],stationary_reference=True)["outcome"],
                         "insufficient")

    def test_temporal_concurrence_global_aliases_and_available_endpoints(self):
        r = adversarial_checks()
        self.assertEqual(r["disjoint_world_motion_output"], "multiple_sources")
        self.assertEqual(r["periodic_reported_image_deg"], 5.)
        self.assertEqual(r["missing_interior_nine_frame_output"], "insufficient")
        self.assertEqual(r["same_endpoints_only_output"], "head")
