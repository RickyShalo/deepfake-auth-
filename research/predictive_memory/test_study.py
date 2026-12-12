"""Fabricated end-to-end checks of role isolation, coverage and score sealing."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research.predictive_memory import metrics, study


class ExperimentTests(unittest.TestCase):
    def test_fraction_depends_on_claimant_and_orientation(self):
        refs = np.array([[-.30, 0, .30], [-.30, .02, .22], [.30, 0, .30]])
        query = np.array([[[-.225, -.075, .075, .225]]])
        f = study.fractions(refs, query)
        np.testing.assert_allclose(f[0, 0, 0], abs(study.RATIOS))
        self.assertAlmostEqual(f[1, 0, 0, 2], .275)
        self.assertGreater(f[1, 0, 0, 3], 1)
        self.assertTrue(np.isnan(f[2, 0, 0, :2]).all())

    def test_known_camera_angles_on_fabricated_three_view_gallery(self):
        rng = np.random.default_rng(7)
        gallery = study.normalize(rng.normal(size=(6, 3, 8)))
        cameras = np.tile([-45., 0., 45.], (6, 1))
        target_angles = np.array([-30., -15., 15., 30.])
        query = np.broadcast_to(target_angles, (6, 2, 4))
        fractions = study.own(study.fractions(cameras, query))
        signed = target_angles / 45
        np.testing.assert_allclose(fractions[0, 0], abs(signed))
        frontal = gallery[:, None, 1, None]
        side = gallery[:, None, [0, 0, 2, 2]]
        expected = study.normalize(frontal + fractions[..., None] * (side - frontal))
        fitted = study.model.fit(gallery[:3], expected[:3], fractions[:3], signed)
        pred = study.model.predict(fitted, gallery[3:], fractions[3:], signed, [1, 2, 0])
        np.testing.assert_allclose(pred['D'], expected[3:], atol=1e-12)

    def test_calibration_ties_and_missing_support(self):
        values = np.r_[1., np.repeat(.8, 3), np.zeros(196), np.nan]
        threshold = metrics.cutoff(values)
        self.assertEqual((values >= threshold).sum(), 1)
        self.assertGreater(threshold, .8)
        with self.assertRaises(ValueError):
            metrics.cutoff(np.array([np.nan]))

    def test_sealed_pipeline_on_fabricated_observations(self):
        # Exercise source sealing on the public implementation with fabricated inputs.
        self.enterContext(patch.object(study, "FILES", tuple(f for f in study.FILES if f.endswith(".py"))))
        rng = np.random.default_rng(332)
        n, d = 12, 9
        people = [f'fabricated-{i}' for i in range(n)]
        galleries = rng.normal(size=(n, 5, d))
        y = rng.normal(size=(n, 2, 9, d))
        angles = np.linspace(-.3, .3, 9)
        query_pose = np.broadcast_to(angles, (n, 2, 9)).copy()
        gallery_pose = np.broadcast_to(angles[::2], (n, 5)).copy()
        groups = study.roles(people)
        self.assertEqual(set.union(*map(set, groups)), set(range(n)))
        bad_gallery, missed, beyond = groups[0][:3]
        galleries[bad_gallery, 0] = np.nan
        y[missed, 0, 1] = np.nan
        query_pose[missed, 0, 1] = np.nan
        query_pose[beyond, 1, 7] = .42
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, lock, run = root / 'dev.npz', root / 'original.json', root / 'run'
            run.mkdir()
            np.savez(source, people=people, gallery=galleries, probe=y, targets=angles,
                     gallery_targets=angles[::2], gallery_yaw=gallery_pose, probe_yaw=query_pose)
            study.write_json(lock, dict(stage='development', observations_sha256=study.digest(source)))
            with patch.object(study, 'SOURCE', source), patch.object(study, 'ORIGINAL_LOCK', lock):
                study.prepare(run)
                study.seal(run)
                with np.load(run / 'inputs0.npz') as inputs:
                    self.assertEqual(set(inputs.files), {'enroll', 'reference_pose', 'query_pose'})
                result = study.score(run)['statistics']
                ledger = result['coverage_ordered_reasons_and_native_A'][0]
                self.assertEqual(ledger['incomplete_gallery'], [8, 24])
                self.assertEqual(ledger['unavailable_return'], [1, 2])
                self.assertEqual(ledger['unsupported_bracket'], [1, 2])
                self.assertEqual(ledger['A_native_scored'], [23, 70])
                self.assertEqual(ledger['scored'], [22, 68])
                d_metrics = result['methods']['D']['shipped']
                self.assertEqual(d_metrics['genuine']['scheduled'], n * 8)
                self.assertEqual(d_metrics['wrong']['scheduled'], n * 3 * 8)
                # Change test group 0's observations. That group's forecast and calibration
                # predictions cannot change. Other rotations legitimately use it for fitting.
                original_receipt = study.read_json(run / 'predictions.json')
                with np.load(run / 'observed0.npz') as archive:
                    modified = -archive['target']
                np.savez(run / 'observed0.npz', target=modified)
                with self.assertRaisesRegex(ValueError, 'changed input'):
                    study.score(run)
                manifest = study.read_json(run / 'source.json')
                manifest['files']['observed0.npz'] = study.digest(run / 'observed0.npz')
                study.write_json(run / 'source.json', manifest)
                study.seal(run)
                replay = study.read_json(run / 'predictions.json')
                for name in ['held0.npz', 'cal0.npz']:
                    self.assertEqual(original_receipt['files'][name], replay['files'][name])
                self.assertNotEqual(original_receipt['files']['held2.npz'], replay['files']['held2.npz'])
                with (run / 'held0.npz').open('ab') as stream:
                    stream.write(b'changed')
                with self.assertRaisesRegex(ValueError, 'changed input or prediction'):
                    study.score(run)


if __name__ == '__main__':
    unittest.main()
