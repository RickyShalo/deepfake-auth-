"""Synthetic controls only. The end-to-end smoke check needs the local frozen model."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from research.readout.test_external import fixture
from .native import ARMS, DIM, diagnostic, dim_control, evaluate, schedule_and_plan


def controls(root):
    plan = fixture(root)
    plan.update(authorized_native_order=["real", "synthetic"], minimum_unique_pairs=2,
                authorized_dim_control=True)
    for i, pair in enumerate(plan["pairs"]):
        for k in (0, 1):
            buffer = BytesIO()
            Image.new("RGB", (20, 16), (128+2*i+k, 0, 0)).save(buffer, "PNG")
            h = sha256(buffer.getvalue()).hexdigest()
            (root/h).write_bytes(buffer.getvalue())
            pair["parents"][k] = h
    plan["pairs"][0]["captures"][0]["real"] = None
    return plan


class Native(unittest.TestCase):
    def test_authorization_and_unambiguous_order(self):
        with TemporaryDirectory() as tmp:
            plan = controls(Path(tmp))
            schedule, expanded = schedule_and_plan(plan, set())
            self.assertEqual(schedule[0], (None, None))
            self.assertEqual(expanded["pairs"][0]["captures"][0]["real"], plan["pairs"][0]["parents"][0])
            for invalid in (dict(authorized_native_order=None), dict(authorized_dim_control=False),
                            dict(minimum_unique_pairs=True),
                            dict(authorized_native_order=["synthetic", "real"]), dict(authorized=False)):
                self.assertRaises(ValueError, schedule_and_plan, dict(plan, **invalid), set())

    def test_same_digital_intervention(self):
        from .forensic_pixels import versions
        im = Image.new("RGB", (256, 256), (128, 48, 20))
        buf = BytesIO()
        im.save(buf, "JPEG")
        data = buf.getvalue()
        with Image.open(BytesIO(data)) as decoded:
            expected, = versions(decoded.convert("RGB"), sha256(data).hexdigest(), ("dim",))
        with Image.open(BytesIO(dim_control(data))) as rendered:
            self.assertEqual(expected.tobytes(), rendered.tobytes())

    def test_support_and_exact_ties(self):
        a = {k: np.array([[0., 1.], [2., 3.]]) for k in ARMS}
        self.assertEqual(diagnostic(a, .01, 2)["status"], "unsupported")
        a["scalar"] = np.array([[0., 0.], [2., 2.]])
        self.assertNotIn("all_close", diagnostic(a, .01, 3))
        r = diagnostic(a, .01, 2)
        self.assertEqual(r["one_use_count"], 2)
        self.assertEqual(r["within_parent"]["scalar"], .5)
        self.assertEqual(r["one_use"]["token"], 1.)

    def test_missingness_stays_visible(self):
        with TemporaryDirectory() as tmp:
            cells, plan = schedule_and_plan(controls(Path(tmp)), set())
        rng = np.random.default_rng(62)
        features = rng.normal(size=(4, len(cells), 2, 392))
        features[0, 1, 0] = np.nan
        features[:2, 2] = np.nan
        dev = [(rng.normal(size=(40, 3, 392)), np.tile([0, 1], 20)) for _ in range(2)]
        grid = evaluate(plan, cells, features, *dev)["cells"]
        self.assertEqual(grid[0]["observed"]["groups"], 2)
        self.assertEqual(grid[1]["native_same_groups"]["groups"], 1)
        self.assertEqual(grid[1]["dim_same_groups"]["groups"], 1)
        self.assertEqual(grid[2]["unresolved_real_synthetic"], [2, 2])
        self.assertEqual(grid[2]["observed"]["status"], "unsupported")
        self.assertEqual((grid[5]["device"], grid[5]["pipeline"]), DIM)
        for i in (0, -1):
            missing = features.copy()
            missing[0, i, 0] = np.nan
            self.assertRaises(ValueError, evaluate, plan, cells, missing, *dev)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        manifest = Path(tmp)/"manifest.json"
        manifest.write_text(json.dumps(controls(manifest.parent)))
        result = json.loads(subprocess.check_output([
            sys.executable, "-B", "-m", "research.reassessment.native", str(manifest),
            "--sha256", sha256(manifest.read_bytes()).hexdigest()]))
        cells = result["cells"]
        assert len(cells) == 12 and all(len(c["methods"]) == 5 for c in cells)
        assert sum(sum(c["available_real_synthetic"]) for c in cells) == 47
        assert cells[1]["native_same_groups"]["groups"] == 1
        assert cells[1]["dim_same_groups"]["groups"] == 1
        assert cells[1]["observed"]["status"] == "unsupported"
        print("Fabricated parent, dim and capture controls passed. 47/48 inputs, 12 cells, 5 methods.")
