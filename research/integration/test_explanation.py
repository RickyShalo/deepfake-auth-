"""Fabricated digital tests. No human data, camera or permanent enrollment."""
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from PIL import Image

import app as web
from detector_runtime import Screen, THRESHOLD
from explanation import explain
from outcome import Outcome
import verify

ONE = torch.zeros(512)
ONE[0] = 1
IMAGE = Image.new("RGB", (32, 32))
CLEAR = Screen("community", -0.25, THRESHOLD)


def photo():
    buf = BytesIO()
    IMAGE.save(buf, "PNG")
    buf.seek(0)
    return buf, "control.png"


class Explanations(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.enterContext(patch("verify.ENROLL_DIR", self.root))
        self.enterContext(patch("enroll.ENROLL_DIR", self.root))
        self.enterContext(patch.dict(web.app.config, TRIAL_STATION=False, CHALLENGE_MODE="roll", PAIR_CHECK=False))
        self.enterContext(patch.dict("os.environ", DFA_TRIAL_LOG=str(self.root/"private.jsonl")))
        torch.save(ONE, self.root / "test.pt")
        self.observe = self.enterContext(patch("verify.face_observation", side_effect=[
            (ONE, IMAGE, 2., None), (ONE, IMAGE, 16., None)]))
        self.screen = self.enterContext(patch("verify.screen_image", return_value=CLEAR))
        self.embed = self.enterContext(patch("verify.get_embedding", return_value=ONE))
        self.client = web.app.test_client()

    def live(self, gesture="roll", pair=False):
        result = verify.authenticate("test", IMAGE, response=IMAGE, direction="right", gesture=gesture, pair_check=pair)
        evidence = explain("challenge", result, binding="passed", direction="right", gesture=gesture, pair_check=pair)
        self.assertEqual((evidence.reason, evidence.passed), (result.reason, result.passed))
        return {check.label: check for check in evidence.checks}

    def test_pass_and_no_extra_measurements(self):
        checks = self.live()
        self.assertTrue(all(c.state == "passed" for c in checks.values()))
        self.assertEqual((self.screen.call_count, self.embed.call_count, self.observe.call_count), (2, 2, 2))
        self.assertIn("+14.0000°", checks["Response"].value)
        self.assertIn("12°", checks["Response"].requirement)
        self.assertEqual(checks["Identity · Start"].requirement, "At least 0.60")

    def test_screen_stops_second_frame(self):
        self.screen.side_effect = [CLEAR, Screen("incumbent", .5, .5)]
        checks = self.live()
        self.assertIn("fallback", checks["Synthetic screening · Response"].value)
        self.assertEqual(checks["Synthetic screening · Response"].state, "failed")
        self.assertEqual(checks["Identity · Response"].state, "not_evaluated")
        self.assertEqual(checks["Response"].state, "not_evaluated")
        self.assertIn("16.0000", checks["Response"].value)
        self.assertNotIn("change", checks["Response"].value)

    def test_unknown_and_missing(self):
        self.observe.side_effect = ValueError("no usable face")
        checks = self.live()
        self.assertEqual(checks["Face localization · Start"].state, "insufficient")
        self.assertEqual(checks["Synthetic screening · Start"].state, "not_evaluated")
        self.assertFalse(checks["Identity · Response"].value)
        missing = explain("photo", verify.authenticate("new", IMAGE))
        self.assertEqual(missing.checks[0].state, "failed")
        self.assertEqual(missing.checks[-1].state, "not_applicable")
        self.assertEqual(self.screen.call_count, 0)

    def test_template_unavailable(self):
        (self.root/"test.pt").write_bytes(b"incomplete")
        checks = self.live()
        self.assertEqual(checks["Enrollment"].state, "unavailable")
        self.assertEqual(checks["Identity · Start"].state, "not_evaluated")

    def test_missing_identity(self):
        self.embed.return_value = ONE*float("nan")
        checks = self.live()
        self.assertEqual(checks["Identity · Start"].state, "insufficient")

    def test_mismatch(self):
        self.embed.return_value = ONE.roll(1)
        checks = self.live()
        self.assertEqual(checks["Identity · Start"].state, "failed")
        self.assertIn("0.0000", checks["Identity · Start"].value)
        self.assertEqual(checks["Face localization · Response"].state, "not_evaluated")

    def test_missing_model(self):
        self.screen.side_effect = RuntimeError("secret path")
        checks = self.live()
        self.assertEqual(checks["Synthetic screening · Start"].state, "unavailable")
        self.assertIn("2.0000", checks["Response"].value)
        self.assertEqual(checks["Identity · Start"].state, "not_evaluated")
        self.assertNotIn("secret", str(checks))

    def test_pair_measurement_is_not_a_pair_decision(self):
        self.observe.side_effect = [(ONE, IMAGE, 0, 0), (ONE, IMAGE, 0, .4)]
        checks = self.live("yaw", True)
        self.assertIn("-0.4000", checks["Response"].value)
        self.assertEqual(checks["Response"].state, "failed")
        self.assertEqual(checks["Pair consistency"].state, "not_evaluated")
        self.assertIn("1.0000", checks["Pair consistency"].value)

    def test_precision_and_repetition(self):
        record = Outcome("identity", [], [dict(reason="identity", cosine=.59999999,
                                               score=THRESHOLD-1e-8, threshold=THRESHOLD)])
        view = explain("photo", record)
        self.assertEqual(view, explain("photo", record))
        self.assertIn("0.59999999", view.checks[3].value)
        self.assertIn(str(THRESHOLD-1e-8), view.checks[2].value)

    def test_exact_tie_and_just_short_of_motion(self):
        self.screen.return_value = Screen("community", THRESHOLD, THRESHOLD)
        screen = self.live()["Synthetic screening · Start"]
        self.assertIn(str(THRESHOLD), screen.value)
        self.assertEqual(screen.state, "failed")
        self.screen.return_value = CLEAR
        self.observe.side_effect = [(ONE, IMAGE, 0, None), (ONE, IMAGE, 11.999999, None)]
        movement = self.live()["Response"]
        self.assertEqual(movement.state, "failed")
        self.assertIn("change +11.999999", movement.value)

    def test_tilt_shortfall_is_first_on_the_result_page(self):
        self.observe.side_effect = [(ONE, IMAGE, -2.5312, None), (ONE, IMAGE, 8.2715, None)]
        with patch("app.choice", return_value="right"):
            self.client.post("/liveness/start", data=dict(name="test", neutral=photo()))
        page = self.client.post("/liveness/verify", data=dict(neutral=photo(), response=photo())).text
        self.assertIn("Login denied", page)
        self.assertIn("The minimum is 12°", page)
        self.assertLess(page.index("10.8° toward the right"), page.index("Try live login again"))
        self.assertLess(page.index("Head movement"), page.index("Identity · Start"))
        self.assertIn("Directed change +10.8027°", page)

    def test_tilt_retry_cues_match_the_measurements(self):
        for start, end, expected in [
                (0, -11.999999, "11.999999° toward the left"),
                (0, 14, "opposite way"),
                (0, 0, "0.0° toward the left"),
                (-11, -25, "starting tilt was 11.0°")]:
            with self.subTest(start=start, end=end):
                self.observe.side_effect = [(ONE, IMAGE, start, None), (ONE, IMAGE, end, None)]
                outcome = verify.authenticate("test", IMAGE, response=IMAGE, direction="left")
                view = explain("challenge", outcome, direction="left", gesture="roll")
                self.assertEqual(view.reason, "motion")
                self.assertIn(expected, view.summary)
                self.assertNotIn("-0.0°", view.summary)

    def test_yaw_retry_does_not_instruct_tilting(self):
        self.observe.side_effect = [(ONE, IMAGE, 0, 0), (ONE, IMAGE, 0, .4)]
        outcome = verify.authenticate("test", IMAGE, response=IMAGE, direction="right", gesture="yaw")
        view = explain("challenge", outcome, direction="right", gesture="yaw")
        self.assertIn("turned the opposite way", view.summary)
        self.assertNotIn("°", view.summary)

    def test_unusable_vector_cannot_count_as_third_enrollment_photo(self):
        for bad in [ONE*0, ONE*float("nan"), ONE[:3], ONE.long()]:
            with self.subTest(shape=bad.shape), patch("enroll.preprocess", return_value=(ONE, IMAGE)), \
                    patch("enroll.screen_image", return_value=CLEAR), patch("enroll.get_embedding", side_effect=[ONE, ONE, bad]):
                result = web.enroll_outcome("new", [IMAGE]*3)
                self.assertEqual(result.reason, "invalid_embedding")
                self.assertFalse((self.root/"new.pt").exists())

    def test_bad_input_and_consumption(self):
        self.client.post("/liveness/start", data=dict(name="test", neutral=photo()))
        invalid = self.client.post("/liveness/verify", data=dict(neutral=photo(), response=(BytesIO(b"x"), "x")))
        self.assertIn("Could not read", invalid.text)
        self.assertIn("check passed", invalid.text)  # binding observed before decoding failed
        self.assertIn("Not evaluated", invalid.text)
        self.assertTrue(invalid.cache_control.no_store)
        replay = self.client.post("/liveness/verify")
        self.assertIn("Challenge expired", replay.text)
        self.assertNotIn("check passed", replay.text)
        self.assertFalse((self.root/"private.jsonl").exists())

    def test_enrollment_failure_before_save(self):
        with patch("enroll.preprocess", return_value=(ONE, IMAGE)), patch("enroll.screen_image", return_value=CLEAR), \
                patch("enroll.get_embedding", side_effect=[ONE, ONE, RuntimeError("secret path")]):
            response = self.client.post("/enroll", data=dict(name="other", photos=[photo() for _ in range(3)]))
        self.assertIn("Identity model unavailable", response.text)
        self.assertIn("2 qualifying photos", response.text)
        self.assertNotIn("secret path", response.text)
        self.assertFalse((self.root/"other.pt").exists())

    def test_no_sensitive_record_expansion(self):
        response = self.client.post("/verify", data=dict(name="test", photo=photo(), trial="genuine"))
        self.assertTrue(response.cache_control.no_store)
        data = json.loads((self.root/"private.jsonl").read_text())
        self.assertEqual(set(data["frames"][0]), {"size", "reason", "score", "threshold", "cosine", "tilt_degrees"})
        self.assertFalse(set(data) & {"evidence", "name", "messages", "template", "photo"})


if __name__ == "__main__":
    unittest.main()
