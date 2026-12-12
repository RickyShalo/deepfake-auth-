"""Controls for a non-mutating sensory view and a development-only decision rule."""
import math
import unittest

import numpy as np
from PIL import Image

from research.sensory.contrast import contrast_view
from research.sensory.experiment import CONDITIONS, fit_rule, linear_score, renditions


class SensoryControls(unittest.TestCase):
    def test_uniform_field_has_neutral_response(self):
        for gray in (0, 64, 255):
            original = Image.new("RGB", (23, 11), (gray,) * 3)
            self.assertEqual(contrast_view(original).getextrema(), ((128, 128),) * 3)

    def test_renditions_preserve_source_and_return_native_size(self):
        ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)
        original = Image.fromarray(ramp).convert("RGB").resize((37, 19))
        initial = original.tobytes()
        conditions = []
        for condition, observation in renditions(original):
            conditions.append(condition)
            pixels = observation.tobytes()
            view = contrast_view(observation)
            self.assertIsNot(view, observation)
            self.assertEqual(view.mode, "RGB")
            self.assertEqual(view.size, original.size)
            self.assertEqual(observation.tobytes(), pixels)
            self.assertNotEqual(view.tobytes(), pixels)
        self.assertEqual(tuple(conditions), CONDITIONS)
        self.assertEqual(original.tobytes(), initial)

    def test_calibration_ties_and_evaluation_isolation(self):
        def row(split, label, raw):
            return dict(split=split, label=str(label), original=raw)
        development = [row("fit", int(x > 0), x) for x in (-2, -1, 1, 2)]
        real = [row("calibration", 0, x) for x in [0] * 98 + [1, 1]]
        rule = fit_rule(development + real, ["original"])
        self.assertGreater(rule["weights"][0], 0)
        self.assertGreater(rule["threshold"], linear_score(rule, real[-1]))
        self.assertEqual(rule["calibration_real_flagged"], 0)
        extra = [row("evaluation", 1, math.inf), row("calibration", 1, math.inf)]
        self.assertEqual(fit_rule(development + real + extra, ["original"]), rule)


if __name__ == "__main__":
    unittest.main()
