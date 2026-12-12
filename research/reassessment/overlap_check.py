"""Synthetic arithmetic and ideal sampling audit only. No biometrics or login imports."""
import json
from pathlib import Path
from timeit import repeat

import numpy as np
from scipy.stats import binom


def interferometer(a, b):
    branches = np.stack((a, b), axis=1) / np.sqrt(2.)
    zero = (branches[:, 0]+branches[:, 1])/np.sqrt(2.)
    return 2.*(zero*zero).sum(axis=1)-1.


def main():
    rng = np.random.default_rng(512)
    vectors = rng.normal(size=(2, 1000, 512))
    a, b = vectors/np.linalg.norm(vectors, axis=-1, keepdims=True)
    s = np.array([-1., -.6, 0., .59, .60, .61, 1.])
    controls = np.zeros((len(s), 512))
    controls[:, 0] = 1.
    other = np.zeros_like(controls)
    other[:, 0] = s
    other[:, 1] = np.sqrt(1.-s**2)
    x, z = np.vstack([a, controls]), np.vstack([b, other])
    exact = (x*z).sum(axis=1)
    measured = interferometer(x, z)
    np.testing.assert_allclose(measured, exact, rtol=0, atol=2e-15)
    timings = {}
    for name, fn in (("dot", lambda: (x*z).sum(axis=1)), ("branches", lambda: interferometer(x, z))):
        timings[name] = 1000*np.median(repeat(fn, number=10, repeat=7))/10
    accept = {n: {str(v): float(binom.sf(4*n//5-1, n, (1+v)*.5)) for v in s[3:6]}
              for n in (100, 1000, 10000)}
    print(json.dumps(dict(pairs=len(x), max_abs=float(np.max(np.abs(exact-measured))),
                          boundary_control=measured[-3], simulated_ms_per_batch=timings,
                          ideal_probability_at_or_above_point60=accept), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
