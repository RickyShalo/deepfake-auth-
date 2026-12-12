"""All observations are fabricated. No participants or external dataset required."""
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from .external import evaluate, extract, validate


def fixture(root):
    def source(key):
        buf = BytesIO()
        Image.new("RGB", (20, 16), (key, 75, 90)).save(buf, "PNG")
        digest = sha256(buf.getvalue()).hexdigest()
        (root/digest).write_bytes(buf.getvalue())
        return digest
    devices = ["dev1", "dev2"]
    pipelines = ["plain", "copy"]
    pairs = []
    for i in range(4):
        parents = [sha256(f"{i}-{k}".encode()).hexdigest() for k in (0, 1)]
        captures = [dict(device=d, pipeline=p, real=source(8*i+2*j), synthetic=source(8*i+2*j+1))
                    for j, (d, p) in enumerate(product(devices, pipelines))]
        pairs.append(dict(group=i+1, family=f"g{i//2}", parents=parents, captures=captures))
    return dict(authorized=True, role="external_assessment", families=["g0", "g1"],
                devices=devices, pipelines=pipelines, pairs=pairs)


class External(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.plan = fixture(self.root)

    def test_template(self):
        schedule = validate(self.plan, set())
        self.assertEqual(len(schedule), 4)
        self.plan["authorized"] = False
        self.assertRaises(ValueError, validate, self.plan, set())

    def test_independence(self):
        p = self.plan["pairs"][0]
        self.assertRaises(ValueError, validate, self.plan, {p["parents"][0]})
        p["captures"][1]["synthetic"] = p["captures"][0]["real"]
        self.assertRaises(ValueError, validate, self.plan, set())

    def test_integrity(self):
        schedule = validate(self.plan, set())
        captures = self.plan["pairs"][0]["captures"]
        (self.root/captures[0]["real"]).write_bytes(b"changed")
        self.assertRaises(ValueError, extract, self.plan, schedule, self.root, lambda _: None)
        captures.pop()
        self.assertRaises(ValueError, validate, self.plan, set())

    def test_missing_capture(self):
        self.plan["pairs"][0]["captures"][0]["synthetic"] = None
        schedule = validate(self.plan, set())
        rng = np.random.default_rng(41)
        x = extract(self.plan, schedule, self.root, lambda _: rng.normal(size=392))
        def group():
            return rng.normal(size=(40, 3, 392)), np.tile([0, 1], 20)
        result = evaluate(self.plan, schedule, x, group(), group())
        self.assertEqual(len(result), 8)
        self.assertEqual(result[0]["available_real_synthetic"], [2, 1])
        self.assertEqual(result[0]["unresolved_real_synthetic"], [0, 1])
        self.assertEqual(result[0]["methods"]["token"]["paired"]["scheduled"], 2)
        self.assertNotIn("token_minus_scalar_fpr_miss", result[0])
        self.assertIn("token_minus_scalar_fpr_miss", result[1])


if __name__ == "__main__":
    # Explicit model-backed smoke check, separate from the fast unit tests.
    import json
    import subprocess
    import sys
    with TemporaryDirectory() as tmp:
        manifest = Path(tmp)/"manifest.json"
        plan = fixture(manifest.parent)
        plan["pairs"][0]["captures"][0]["real"] = None
        manifest.write_text(json.dumps(plan))
        result = json.loads(subprocess.check_output([
            sys.executable, "-B", "-m", "research.readout.external", str(manifest),
            "--sha256", sha256(manifest.read_bytes()).hexdigest()]))
        assert len(result["cells"]) == 8
        assert result["cells"][0]["unresolved_real_synthetic"] == [1, 0]
        assert all(len(c["methods"]) == 5 for c in result["cells"])
        print("Verified solid-color controls through the frozen model, 31 of 32 scheduled, 8 cells, 5 readouts.")
