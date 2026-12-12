"""Fabricated annotation and geometry controls."""
import unittest
import numpy as np
from .check import errors, eyes, summary


class Controls(unittest.TestCase):
    def test_geometry(self):
        pair = np.array([[1., 1.], [11., 1.]])
        np.testing.assert_allclose(errors(pair, pair), [0]*5)
        a = np.sqrt(2)/10
        np.testing.assert_allclose(errors(pair+1, pair), [a, 0, 0, 0, a])
        self.assertAlmostEqual(errors(np.array([[1, 1], [1, 11]]), pair)[3], 90)
        self.assertAlmostEqual(errors(np.array([[2, 1], [10, 1]]), pair)[2], -.2)

    def test_allowlist_and_missing(self):
        keys = [f"{a}{i:02d}" for i in range(76) for a in "xy"]
        coords = ["0"] * 152
        prefix = [("name,tag," + ",".join(keys)).encode(), b"other,tag,nonnumeric",
                  ("missing,tag," + ",".join(coords)).encode()]
        coords[62:64], coords[72:74] = ["1","2"], ["6","7"]
        data = prefix + [("ok,tag," + ",".join(coords)).encode()]
        pairs = list(eyes(iter(data), {b"ok": 1, b"missing": 2}))
        self.assertEqual(len(pairs), 1)
        np.testing.assert_array_equal(pairs[0][1], [[1, 2], [6, 7]])
        a = np.full((2, 3, 5), np.nan)
        self.assertEqual(summary(a)["scored"], 0)
        a[0, 1:] = 1
        a[1, 0] = 0
        self.assertEqual(summary(a)["mean_lo_hi"]["center"][0], .5)
