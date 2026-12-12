"""Ideal 7+1 qubit comparison on measured SFace vectors. Return scalars only."""
import numpy as np
from research.reassessment.overlap_check import interferometer

SHOTS = (16, 64, 256, 1024, 4096, 16384)


def comparison(references, observation):
    refs = np.asarray(references, dtype=np.float64)
    probe = np.asarray(observation, dtype=np.float64)
    if refs.shape != (3, 128) or probe.shape != (128,):
        raise ValueError("Expected three SFace references and a current SFace vector.")

    def normalized(x):
        norm = np.linalg.norm(x, axis=-1, keepdims=True)
        if not np.isfinite(norm).all() or (norm < 1e-10).any():
            raise ValueError("No usable vector direction.")
        return x / norm

    gallery = normalized(normalized(refs).sum(axis=0))
    current = normalized(probe)
    cosine = float(gallery @ current)
    simulated = float(interferometer(gallery[None], current[None])[0])
    p = min(1., max(0., (1. + simulated) / 2.))
    # The estimator 2K/n - 1 has variance 4p(1-p)/n for K ~ Binomial(n,p).
    return dict(cosine=cosine, simulated=simulated, difference=abs(cosine - simulated),
                p=p, se={n: float(2*np.sqrt(p*(1-p)/n)) for n in SHOTS})
