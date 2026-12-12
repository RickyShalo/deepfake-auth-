"""Fabricated identities, independent pose, missing observations and threshold controls."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from research.view_memory import study


def fixture(n=6):
    rng = np.random.default_rng(841)
    directions = rng.normal(size=(n, 1, 512))
    gallery = study.unit(directions + rng.normal(size=(n, 5, 512))).astype("float32")
    probes = study.unit(directions[:, None] + rng.normal(size=(n, 2, 9, 512))).astype("float32")
    targets = np.linspace(-.3, .3, 9)
    return dict(people=np.array([f"artificial{i}" for i in range(n)]), gallery=gallery, probe=probes,
                targets=targets, familiar=np.arange(9) % 2 == 0,
                gallery_yaw=np.tile(targets[::2], (n, 1)), probe_yaw=np.tile(targets, (n, 2, 1)))


class StudyTests(unittest.TestCase):
    def test_ranked_and_geometry_selectors(self):
        refs = np.eye(5, dtype=np.float32)
        yaw = np.array([-.30, -.15, 0, .15, .30])
        q = refs[0]
        scores = [study.similarity(m, study.memory(m, refs, yaw), q, -.25) for m in study.METHODS]
        np.testing.assert_allclose(scores, [1/np.sqrt(5), .5, .5, 0], rtol=1e-6)
        for m in ("A", "B"):
            swapped = study.memory(m, refs, yaw[::-1])
            self.assertEqual(study.similarity(m, swapped, q, -.25), scores[study.METHODS.index(m)])
        # Midpoint tie between second and third candidates resolves by enrollment slot.
        tied = np.array([-2, -1, 0, 1, 2])
        self.assertEqual(study.similarity("C", study.memory("C", refs, tied), refs[1], 0), .5)

    def test_compact_boundaries_and_neighbors(self):
        rng = np.random.default_rng(5)
        refs = study.unit(rng.normal(size=(5, 512))).astype("float32")
        q = refs[3]
        labels = np.array([-5, -1, .05, 3, 4], np.float32)
        full = study.memory("C", refs, labels)
        compact = study.memory("compact_C", refs, labels)
        # Each boundary, immediately on either side, extremes, and all five labels.
        edges = compact[1].astype(np.float32)
        positions = np.concatenate([labels, edges, np.nextafter(edges, np.float32(-np.inf)),
                                    np.nextafter(edges, np.float32(np.inf)), [-8, 8]])
        for pos in positions:
            # Pose measurements have float32 precision in the registered implementation.
            y = np.float32(pos)
            self.assertAlmostEqual(study.similarity("C", full, q, y),
                                   study.similarity("compact_C", compact, q, y), places=6)
        self.assertEqual(compact[0].nbytes + compact[1].nbytes, 8216)

    def test_top_two_dominates_pose_and_all_mean_equivalence(self):
        data = fixture()
        scores, _, _, _, compact = study.score(data)
        np.testing.assert_allclose(compact, scores[2], atol=5e-7, rtol=0)
        self.assertTrue(np.all(scores[1] + 1e-6 >= scores[2]))
        self.assertTrue(np.all(scores[1] + 1e-6 >= scores[3]))
        refs, q = data["gallery"][0], data["probe"][0, 0, 0]
        self.assertAlmostEqual(np.mean(refs @ q), scores[0, 0, 0, 0, 0] * np.linalg.norm(refs.mean(0)), places=6)

    def test_coverage_decisions_and_intervals(self):
        data = fixture(4)
        # One enrolled gallery lost; one owner of a different gallery has a missing probe.
        data["gallery"][0, 2] = np.nan
        data["gallery_yaw"][0, 2] = np.nan
        data["probe"][1, 0, 0] = np.nan
        data["probe_yaw"][1, 0, 0] = np.nan
        scores, coverage, _, timing, _ = study.score(data)
        self.assertEqual(coverage["complete_galleries"], 3)
        self.assertEqual(timing["C"]["retained_numeric_bytes"], 10260)
        cuts = study.fit(scores)
        out = study.analyze(scores, data["targets"], data["familiar"], cuts)
        for m in study.METHODS:
            dev = out["all"]["methods"][m]["development"]
            self.assertEqual((dev["fnmr"]["scheduled"], dev["fnmr"]["scored"]), (72, 53))
            self.assertEqual(dev["fmr"]["scored"], 160)
            self.assertLessEqual(dev["fmr"]["conditional"], .01)
        cells = out["all"]["paired"]["development"]["C_minus_B"]["paired_intervals"]
        diff = out["all"]["methods"]["C"]["development"]["fnmr"]["operational"] - out["all"]["methods"]["B"]["development"]["fnmr"]["operational"]
        self.assertAlmostEqual(cells["operational_fnmr"]["estimate"], diff)
        self.assertEqual(cells["operational_fnmr"]["valid_replicates"], 2000)

    def test_fabricated_lock_receipt_and_no_evaluation_refit(self):
        # Use a fabricated receipt and file list. The original study required a sealed portrait.
        self.enterContext(patch("research.view_memory.acquire.configuration", return_value={"fixture": True}))
        self.enterContext(patch.object(study, "FILES", ("research/view_memory/study.py",)))
        from research.view_memory.acquire import configuration
        import shutil
        data = fixture()
        def write_source(folder, stage, cut_hash=None):
            folder.mkdir()
            np.savez(folder / "observations.npz", **data, gallery_targets=data["targets"][::2])
            src = folder / "observations.npz"
            receipt = dict(stage=stage, config=configuration(), observations_sha256=sha256(src.read_bytes()).hexdigest(),
                           development_lock_sha256=cut_hash)
            (folder / "receipt.json").write_text(json.dumps(receipt))
            return src
        with TemporaryDirectory() as d, patch.object(study, "PRIVATE", Path(d).resolve()):
            root = Path(d)
            expected = {s: [f"{s}{i}" for i in range(6)] for s in ("development", "evaluation")}
            with patch.object(study, "roster", side_effect=expected.__getitem__):
                data["people"] = np.array(expected["development"])
                dev = write_source(root / "dev", "development")
                study.run("development", dev, root / "dev-score")
                lock = root / "dev-score/lock.json"
                fingerprint = sha256(lock.read_bytes()).hexdigest()
                data["people"] = np.array(expected["evaluation"])
                evaluation = write_source(root / "eval", "evaluation", fingerprint)
                with patch.object(study, "fit", side_effect=AssertionError("unexpected evaluation fit")):
                    study.run("evaluation", evaluation, root / "eval-score", lock, fingerprint)
                self.assertEqual(json.loads(lock.read_bytes())["thresholds"],
                                 json.loads((root / "eval-score/summary.json").read_bytes())["thresholds"])
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    study.run("evaluation", evaluation, root / "bad", lock, "0" * 64)
                shutil.copyfile(root / "dev/receipt.json", root / "eval/receipt.json")
                with self.assertRaisesRegex(ValueError, "acquisition evidence"):
                    study.run("evaluation", evaluation, root / "bad", lock, fingerprint)

    def test_no_tie_leakage_or_partial_invalid_slot(self):
        scores = np.ones((4, 6, 2, 9, 6))
        self.assertEqual(set(study.fit(scores).values()), {np.nextafter(1., np.inf)})
        data = fixture()
        data["probe"][0, 0, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            study.score(data)
        data = fixture()
        data["gallery_yaw"][0, 1] = np.nan
        with self.assertRaises(ValueError):
            study.score(data)


if __name__ == "__main__":
    unittest.main()
