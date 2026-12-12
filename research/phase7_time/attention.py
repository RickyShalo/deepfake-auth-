"""Post hoc readout check. Hold retention fixed while removing dynamic focus."""
import json
from pathlib import Path

import numpy as np
import torch

from .batch import load, panel, subset
from .model import load as load_heads


@torch.no_grad()
def audit(assets, root):
    models, coef, cut = load_heads(root)
    replay = subset(load(assets), [slice(17, 21)] * 2)[1]
    result = {"error_coefficients": [m.surprise.item() for m in models]}
    for style in ("same", "change"):
        batch = panel(replay, coef, style, 4)
        x = batch["data"][0]
        assert x[:, 11:, 4].all()
        full = [model(x) for model in models]
        # Zeroing just the multiplier of regional errors leaves each fitted
        # location preference, absolute feature, quality and reset signal intact.
        static = []
        for model in models:
            value = model.surprise.clone()
            model.surprise.zero_()
            static.append(model(x))
            model.surprise.copy_(value)
        for a, b in zip(full, static):
            for idx in (1, 2):
                torch.testing.assert_close(a[idx], b[idx], rtol=0, atol=0)

        def mean(outputs, index):
            return torch.stack([row[index] for row in outputs]).mean(0).numpy()

        actual = mean(full, 0).astype(float).reshape(-1, 4)
        with np.load(root / f"{style}4.npz") as saved:
            np.testing.assert_array_equal(actual, saved["integrated"])
        fixed = mean(static, 0).astype(float).reshape(-1, 4)
        # Focus is independent of the claimed gallery. Count each episode once.
        first, prior = [mean(rows, 3)[:, 11] for rows in (full, static)]
        for weights in (first, prior):
            np.testing.assert_array_equal(weights, np.repeat(weights[::4], 4, axis=0))
        first, prior = first[::4], prior[::4]
        shifted = .5 * np.abs(first - prior).sum(-1)
        result[style] = dict(
            episodes=len(first), region_families=["native", "early"],
            mean_mass_shifted=shifted.mean(0).tolist(),
            top_region_changed=(first.argmax(-1) != prior.argmax(-1)).sum(0).tolist(),
            max_abs_score_delta=float(np.max(np.abs(actual - fixed))),
            directed_claims=actual.size, decisions_changed=int(((actual >= cut) != (fixed >= cut)).sum()),
        )
    return result


if __name__ == "__main__":
    torch.set_num_threads(2)
    print(json.dumps(audit(Path(".runtime/phase7"), Path(".runtime/phase7_time")),
                     indent=2, allow_nan=False))
