"""No camera or private station files. Optional integration uses authorized digital controls."""
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image

from . import worker


def jpeg(frame):
    buffer = BytesIO()
    frame.save(buffer, "JPEG", quality=90)
    return worker.PREFIX + b64encode(buffer.getvalue()).decode("ascii")


def payload(refs, sequence):
    return dict(refs=refs, slots=[dict(ms=240*i, image=x) for i, x in enumerate(sequence)])


class Protocol(unittest.TestCase):
    def test_coverage_and_clock(self):
        body = payload([""] * 3, [None] * 26)
        worker.validate(body)
        body["slots"][-1].update(image="bad", ms=6239)
        worker.validate(body)
        for ms in (5999, 6240, -1, True, 6000.0):
            body["slots"][-1]["ms"] = ms
            with self.assertRaises(worker.Invalid):
                worker.validate(body)
        for bad in ({}, dict(body, refs=[]), payload([""]*3, []), payload([""]*3, [None]*27)):
            with self.assertRaises(worker.Invalid):
                worker.validate(bad)
        body["slots"][-1].update(image=None, ms=6001)
        with self.assertRaises(worker.Invalid):
            worker.validate(body)

    def test_decode_limits(self):
        for bad in (None, "no", worker.PREFIX+"!", worker.PREFIX+"A"*1024**2,
                    jpeg(Image.new("RGB", (641, 480))), jpeg(Image.new("RGB", (640, 481)))):
            self.assertIsNone(worker.decode(bad))
        x = worker.decode(jpeg(Image.new("RGB", (640, 480), "red")))
        self.assertEqual(x.shape, (480, 640, 3))
        self.assertEqual(x.dtype.name, "uint8")
        self.assertGreater(x[0, 0, 0], 250)
        self.assertLess(x[0, 0, 2], 5)


SAMPLES = [Path("samples") / (s+".png") for s in ("enroll", "enroll2", "enroll3", "probe")]


@unittest.skipUnless(all(p.is_file() for p in SAMPLES) and (worker.HEADS/"config.json").is_file(),
                     "requires local corrected Phase 7 heads and authorized milestone controls")
class RGB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cut = worker.verify(check=True)
        gallery = []
        for file in SAMPLES:
            with Image.open(file) as f:
                im = f.convert("RGB")
                im.thumbnail((640, 480))
                gallery.append(im)
        cls.refs = [jpeg(f) for f in gallery[:3]]
        p = gallery[3]
        pair = Image.new("RGB", (640, 480))
        for offset in (0, 320):
            pair.paste(p.resize((320, 220)), (offset, 120))
        cls.seq = [jpeg(p), jpeg(p), None, "invalid", jpeg(pair),
                   jpeg(Image.new("RGB", (400, 300))), jpeg(p.transpose(Image.Transpose.FLIP_LEFT_RIGHT))]

    def test_reject_bad_reference_or_reference_reuse(self):
        for refs in ([self.refs[0]]*3, self.refs[:2]+["x"], self.refs[:2]+[self.seq[4]]):
            with self.assertRaises(worker.Invalid):
                worker.run(payload(refs, self.seq[:1]), self.cut)
        row = worker.run(payload(self.refs, self.refs[:1]), self.cut)["rows"][0]
        self.assertEqual(row["stage"], "duplicate")
        self.assertIsNone(row["current"])

    def test_offline_parity_and_gaps(self):
        import numpy as np
        from research.phase7.rgb import observe
        from research.phase7_time.batch import baselines

        # Freeze the independent Phase 7 control values without requiring its study archive.
        cuts = {"integrated": -0.8084259033203124, "current": 0.30698266625404363,
                "fixed": 0.2824180126190186}
        self.assertEqual(self.cut, cuts["integrated"])
        report = worker.run(payload(self.refs, self.seq), self.cut)
        json.dumps(report, allow_nan=False)
        rows = report["rows"]
        self.assertEqual([r["stage"] for r in rows],
                         ["ok", "duplicate", "missing", "invalid", "ambiguous", "absent", "ok"])
        recorded = []
        _, offline = observe([worker.decode(r) for r in self.refs],
                             [lambda x=x: worker.decode(x) for x in self.seq], 26,
                             on_measurement=recorded.append)
        ref = np.stack(recorded[:3])[None]
        h = np.full((len(rows), ref.shape[-1]), np.nan, "f")
        for i, (row, original) in enumerate(zip(rows, offline, strict=True)):
            for k in ("expected", "observed", "earlier", "current", "score", "retain"):
                self.assertEqual(row[k], original[k])
            if row["stage"] == "ok":
                h[i] = recorded[3+i]
                gallery = ref[0, :, :128].astype(float).mean(0)
                current = h[i, :128].astype(float)
                cosine = gallery @ current / (np.linalg.norm(gallery) * np.linalg.norm(current))
                q = row["quantum"]
                self.assertAlmostEqual(q["cosine"], cosine, places=6)
                self.assertLess(q["difference"], 2e-15)
                self.assertAlmostEqual(2*q["p"]-1, q["cosine"])
                scores, _ = baselines(ref, h[:i+1])
                for out, control in (("alone", "current"), ("reset", "fixed")):
                    self.assertEqual(row[out], float(scores[control][0]) >= cuts[control])
            else:
                self.assertNotIn("quantum", row)
                self.assertTrue(row["earlier"])
                for k in ("current", "score", "retain", "observed", "alone", "reset"):
                    self.assertIsNone(row[k])

    def test_no_future_or_prior_attempt_influence(self):
        def replay(seq):
            return worker.run(payload(self.refs, seq), self.cut)["rows"]
        prefix = replay(self.seq[:2])
        self.assertEqual(prefix, replay(self.seq)[:2])
        self.assertFalse(replay([None])[0]["earlier"])

    def test_fail_before_loading_tampered_head(self):
        bad_pin = {"final-integrated-17.pt": "0"*64}
        with patch.dict(worker.PINS, bad_pin), patch("torch.load") as load:
            with self.assertRaisesRegex(worker.Invalid, "final-integrated-17.pt"):
                worker.verify(check=True)
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
