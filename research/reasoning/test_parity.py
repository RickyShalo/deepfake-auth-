"""Differential and malformed-input checks limited to the project's offline verifier fixtures."""
import unittest
from unittest.mock import patch

from research.reasoning.parity import PUBLIC, CUTOFF, compare, public_records, public_witness, replay


def numeric_row(*, direction="right", mode="roll"):
    a = {"score": 0., "threshold": CUTOFF["community"], "cosine": .60,
         "tilt_degrees": 0., "yaw": 0.}
    b = dict(a, tilt_degrees=12., yaw=-.25)
    return dict(detector="community", route="challenge", frames=[a,b],
                direction=direction, challenge_mode=mode)


def existing_fixture_comparison():
    # Import inside the separate verifier fixture process: its module configures a temporary station.
    from research.integration import test_transactions as fixtures
    import verify

    original = verify.authenticate
    rows, models = [], []

    def capture(*args, **kwargs):
        actual_screen = verify.screen_image
        measured_models = []
        def measure(*a, **kw):
            measurement = actual_screen(*a, **kw)
            measured_models.append(measurement.detector)
            return measurement
        with patch.object(verify, "screen_image", measure):
            out = original(*args, **kwargs)
        models.append(measured_models)
        rows.append(dict(route="challenge" if kwargs.get("response") is not None else "photo",
                         detector="community", direction=kwargs.get("direction"),
                         challenge_mode=kwargs.get("gesture","roll"),
                         cross_frame_required=kwargs.get("pair_check",False),
                         frames=out.frames, pair_cosine=out.pair_cosine,
                         passed=out.passed, reason=out.reason))
        return out

    tests = unittest.defaultTestLoader.loadTestsFromModule(fixtures)
    with patch.object(verify, "authenticate", capture):
        run = tests.run(unittest.TestResult())
    if run.errors or run.failures:
        raise AssertionError("an existing isolated shipped regression failed")
    return run.testsRun, compare(rows, detector_observations=models)


class ParityTests(unittest.TestCase):
    @unittest.skipUnless(PUBLIC.is_file(), "Historical records excluded")
    def test_archived_numeric_reasons_are_blind(self):
        for r in public_records():
            result = replay(r,upstream=public_witness(r))
            self.assertEqual((result.reason,result.passed),(r["reason"],r["passed"]))
            corrupted = dict(r, reason="impossible", passed=not r["passed"])
            if result.basis == "numeric":
                corrupted["frames"] = [dict(f, reason="impossible") for f in r["frames"]]
            self.assertEqual(result, replay(corrupted,upstream=public_witness(r)))

    def test_absent_context_and_incomplete_scores(self):
        self.assertEqual(replay({"route":"challenge","frames":[]}).basis,"incomplete")
        row = numeric_row()
        del row["frames"][0]["cosine"]
        self.assertFalse(replay(row).passed)
        row["frames"][0]["score"] = float("nan")
        self.assertEqual(replay(row).basis,"incomplete")
        row=numeric_row()
        row["frames"][0]["threshold"] = float("inf")
        self.assertEqual(replay(row).basis,"incomplete")
        row=numeric_row()
        row["cross_frame_required"]=True
        self.assertEqual(replay(row).basis,"incomplete")
        self.assertEqual(replay(dict(row,pair_cosine=None)).reason,"cross_frame_identity")

    def test_first_stop_boundaries_and_optional_features(self):
        row=numeric_row()
        self.assertTrue(replay(row).passed)
        self.assertTrue(replay(numeric_row(mode="yaw")).passed)
        self.assertEqual(replay(numeric_row(mode="yaw",direction="left")).reason,"motion")
        row["frames"][0]["score"]=CUTOFF["community"]
        row["frames"][1]["cosine"]=-.5
        self.assertEqual(replay(row).reason,"synthetic_screen")
        self.assertEqual(replay(row).gates["identity:1"],"not_evaluated")
        row=numeric_row()
        row["cross_frame_required"]=True
        row["pair_cosine"]=.5
        self.assertTrue(replay(row).passed)
        row["pair_cosine"]=.499
        self.assertEqual(replay(row).reason,"cross_frame_identity")
        row["direction"]="left"
        self.assertEqual(replay(row).reason,"motion")
        self.assertFalse(replay(row,upstream="invalid_challenge").passed)

    def test_shipped_differential_fixtures(self):
        tests, report = existing_fixture_comparison()
        self.assertEqual(tests, 21)
        self.assertGreater(report["records"],10)
        self.assertEqual(report["records"],report["counts"]["reason_and_accept_flag_match"])
        self.assertIn("witness",report["counts"])
