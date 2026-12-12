"""Signed overlap and finite-shot controls with no participant inputs."""
import unittest

import numpy as np
from scipy.stats import binom

from .quantum import comparison, SHOTS


class Simulation(unittest.TestCase):
    def test_signed_overlap(self):
        a, b = np.eye(128)[:2]
        for s in (-1., -.6, 0., .6, 1.):
            q = comparison([a, 2*a, 3*a], (a*s + b*np.sqrt(1-s*s))*3)
            self.assertAlmostEqual(q["cosine"], s)
            self.assertAlmostEqual(q["simulated"], s)
            self.assertAlmostEqual(q["p"], (1+s)/2)
            self.assertLess(q["difference"], 2e-15)

    def test_standard_error_from_exact_shot_distribution(self):
        a, b = np.eye(128)[:2]
        q = comparison([a]*3, .6*a + .8*b)
        for n in SHOTS:
            counts = np.arange(n+1)
            estimate = 2*counts/n - 1
            variance = np.dot((estimate-.6)**2, binom.pmf(counts, n, .8))
            self.assertAlmostEqual(variance, q["se"][n]**2)
            if n//4 in SHOTS:
                self.assertAlmostEqual(q["se"][n]*2, q["se"][n//4])

    def test_gallery_and_invalid_inputs(self):
        a, b, c = np.eye(128)[:3]
        q = comparison([a, 10*b, c], -b)
        self.assertAlmostEqual(q["simulated"], -1/np.sqrt(3))
        for invalid in (a[:-1], np.zeros_like(a), np.full_like(a, np.nan)):
            with self.assertRaises(ValueError):
                comparison([a,b,c], invalid)
