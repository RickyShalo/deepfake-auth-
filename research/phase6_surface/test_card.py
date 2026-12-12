from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from .card import STAGES, controls, interpret, measure, predict, score


class Card(unittest.TestCase):
    def test_explanations_and_non_identifiability(self):
        rows = controls()["rows"]
        self.assertEqual(rows["moved"]["trace"][1]["remaining"],
                         ["surface", "shadow", "occluder"])
        self.assertEqual(rows["moved"]["trace"][2]["remaining"], ["shadow"])
        self.assertEqual(rows["nearer"]["trace"][2]["remaining"], ["surface", "occluder"])
        self.assertEqual(rows["nearer"]["outcome"], "occluder")
        self.assertEqual(rows["glitch"]["outcome"], "transient")
        self.assertEqual(rows["retained"], rows["never_moves"])
        self.assertEqual(rows["no_parallax_measure"]["outcome"], "unresolved")
        self.assertEqual(rows["no_initial"]["outcome"], "no_initial_measurement")
        self.assertEqual(rows["contradiction"]["outcome"], "conflict")
        self.assertEqual(controls()["summary"]["witness_comparison"],
                         dict(correct=4, incorrect=1, abstained=2, unverified=1))

    def test_withheld_view_forecast(self):
        ref = np.random.default_rng(2).integers(90, 180, (64,96,3), dtype=np.uint8)
        a = ref.copy()
        a[24:40,40:56] //= 2
        c = ref.copy()
        c[24:40,16:32] //= 2
        def run(last):
            order = []
            def read(stage):
                order.append(stage)
                return {"reference":ref, "view":last}.get(stage, a)
            result = interpret(read)
            self.assertEqual(tuple(order), STAGES)
            return result
        first, second = run(a), run(c)
        self.assertEqual(first["trace"][:-1], second["trace"][:-1])
        self.assertEqual(first["trace"][-1]["expected"], second["trace"][-1]["expected"])
        self.assertEqual((first["outcome"], second["outcome"]), ("surface","occluder"))

    def test_measurement_limits(self):
        image = np.random.default_rng(2).integers(90, 180, (64,96,3), dtype=np.uint8)
        self.assertEqual(measure(image, (image*.7).astype(np.uint8)), "-")
        self.assertEqual(measure(image, image*0), "invalid")
        self.assertEqual(measure(None, image), "missing")
        self.assertRaises(ValueError, measure, image[1:], image)

    def test_manifest_and_missing_measurements(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            row = dict.fromkeys(STAGES)
            row["id"] = "w"
            plan = dict(authorized=True, takes=[row])
            self.assertEqual(predict(plan, root)["w"]["outcome"], "no_initial_measurement")
            self.assertRaises(ValueError, predict, dict(plan, authorized=False), root)
            self.assertRaises(ValueError, predict, dict(plan, takes=[row, row]), root)
            image = np.random.default_rng(3).integers(95, 155, (64,96,3), dtype=np.uint8)
            for i, key in enumerate(STAGES):
                buffer = BytesIO()
                capture = image.copy()
                capture[0,0] += i
                if key != "reference":
                    capture[24:40,40:56] //= 2
                Image.fromarray(capture).save(buffer, "PNG")
                row[key] = sha256(buffer.getvalue()).hexdigest()
                (root/row[key]).write_bytes(buffer.getvalue())
            out = predict(plan, root)
            self.assertEqual(out["w"]["outcome"], "surface")
            self.assertEqual(score(out, {})["witness_comparison"]["missing_witness"], 1)
            self.assertRaises(ValueError, score, out, {"x":"surface"})
            self.assertRaises(ValueError, score, out, {"w":"unknown"})
            row["view"] = row["lamp"]
            repeat = predict(plan, root)["w"]
            self.assertEqual(repeat["repeated_files"], ["view"])
            self.assertEqual(repeat["outcome"], "unresolved")
            (root/row["spot"]).write_bytes(b"changed")
            self.assertRaises(ValueError, predict, plan, root)
