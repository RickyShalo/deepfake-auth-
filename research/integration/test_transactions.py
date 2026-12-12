"""Regression controls for the integrated gates. All aliases, landmarks and vectors here are artificial."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from html.parser import HTMLParser
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
scratch = TemporaryDirectory()
folder = Path(scratch.name)
os.environ.update(DFA_ENROLL_DIR=str(folder), DFA_TRIAL_LOG=str(folder / "trials.jsonl"),
                  HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import app as web
import enroll
from detector_runtime import Screen, THRESHOLD, verify_digest
from face_utils import head_yaw
from outcome import Outcome
from trial_log import load_trials, matches_condition
import verify

ONE = torch.zeros(512)
ONE[0] = 1
FRAME = Image.new("RGB", (48, 32))
LOCKED = Screen("community", -1.25, THRESHOLD)


def file():
    stream = BytesIO()
    FRAME.save(stream, "PNG")
    stream.seek(0)
    return stream, "frame.png"


class Gates(unittest.TestCase):
    def setUp(self):
        # Another test may have imported the app before this fixture set its environment.
        self.enterContext(patch.object(verify, "ENROLL_DIR", folder))
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.path = folder / "example.pt"
        torch.save(ONE, self.path)
        self.addCleanup(self.path.unlink, missing_ok=True)
        def stub(name, **kwargs):
            return self.stack.enter_context(patch("verify." + name, **kwargs))
        self.observations = stub("face_observation", side_effect=self.observe)
        self.screen = stub("screen_image", return_value=LOCKED)
        self.embed = stub("get_embedding", return_value=ONE)
        self.load = stub("load_template", wraps=verify.load_template)
        self.roll = (0, -12)
        self.yaw = (0, .25)

    def observe(self, image, *, yaw):
        i = self.observations.call_count - 1
        return ONE, FRAME, self.roll[i], self.yaw[i] if yaw else None

    def live(self, **kwargs):
        return verify.authenticate("example", FRAME, response=FRAME, direction="left", **kwargs)

    def counts(self):
        return tuple(x.call_count for x in (self.observations, self.screen, self.load, self.embed))

    def test_default_gate_and_work_counts(self):
        result = self.live()
        self.assertEqual(result.reason, "accepted")
        self.assertEqual(self.counts(), (2, 2, 1, 2))
        self.assertIsNone(result.pair_cosine)
        self.assertEqual([r["cosine"] for r in result.frames], [1, 1])
        self.assertTrue(all("yaw" not in r for r in result.frames))

    def test_screen_boundary_and_early_stop(self):
        self.screen.return_value = Screen("community", THRESHOLD, THRESHOLD)
        self.assertEqual(self.live().reason, "synthetic_screen")
        self.assertEqual(self.counts(), (1, 1, 0, 0))

    def test_second_screen(self):
        self.screen.side_effect = [LOCKED, Screen("incumbent", .50, .50)]
        self.assertEqual(self.live(pair_check=True).reason, "synthetic_screen")
        self.assertEqual(self.counts(), (2, 2, 1, 1))

    def test_missing_enrollment(self):
        self.path.unlink()
        self.assertEqual(self.live().reason, "unknown_enrollment")
        self.assertEqual(self.counts(), (0, 0, 0, 0))

    def test_malformed_template(self):
        self.path.write_bytes(b"invalid")
        self.assertEqual(self.live().reason, "template_unavailable")
        self.assertEqual(self.counts(), (1, 1, 1, 0))
        for bad in [torch.zeros(512), torch.full((512,), float("nan")), torch.ones(3), {}]:
            torch.save(bad, self.path)
            with self.assertRaises(ValueError):
                self.load(self.path)

    def test_missing_screen(self):
        self.screen.side_effect = FileNotFoundError("private path")
        result = self.live()
        self.assertEqual(result.reason, "model_unavailable")
        self.assertNotIn("private path", str(result))
        self.assertEqual(self.counts(), (1, 1, 0, 0))
        with self.assertRaises(FileNotFoundError):
            verify_digest(folder / "missing.safetensors", "0" * 64)

    def test_localization_failure(self):
        self.observations.side_effect = ValueError("expected exactly one face in the photo")
        self.assertEqual(self.live().reason, "localization")
        self.assertEqual(self.counts(), (1, 0, 0, 0))

    def test_identity_model_unavailable(self):
        self.embed.side_effect = RuntimeError("private detail")
        result = self.live()
        self.assertEqual(result.reason, "model_unavailable")
        self.assertNotIn("private detail", str(result))
        self.assertEqual(self.counts(), (1, 1, 1, 1))

    def test_invalid_identity_measurement(self):
        self.embed.return_value = ONE * float("nan")
        result = self.live()
        self.assertEqual(result.reason, "identity")
        json.dumps(result.frames, allow_nan=False)

    def test_yaw_and_pair_success(self):
        self.roll = (40, 40)
        result = self.live(gesture="yaw", pair_check=True)
        self.assertEqual(result.reason, "accepted")
        self.assertEqual(result.pair_cosine, 1)
        self.assertEqual(self.counts(), (2, 2, 1, 2))

    def test_pair_never_replaces_second_identity(self):
        self.embed.side_effect = [ONE, ONE.roll(1)]
        result = self.live(pair_check=True)
        self.assertEqual(result.reason, "identity")
        self.assertIsNone(result.pair_cosine)
        self.assertEqual([r["reason"] for r in result.frames], ["accepted", "identity"])

    def test_pair_is_an_independent_gate(self):
        a, b = .65 * ONE + .76 * ONE.roll(1), .65 * ONE - .76 * ONE.roll(1)
        self.embed.side_effect = [a, b]
        result = self.live(pair_check=True)
        self.assertTrue(all(row["cosine"] >= .6 for row in result.frames))
        self.assertLess(result.pair_cosine, .5)
        self.assertEqual(result.reason, "cross_frame_identity")
        self.assertEqual(self.counts(), (2, 2, 1, 2))

    def test_yaw_directions_and_neutral_limit(self):
        for start, end, direction, expected in [
            (0, .25, "left", True), (0, -.25, "right", True), (.15, .40, "left", True),
            (.16, .50, "left", False), (0, .24, "left", False), (0, -.3, "left", False),
            (0, 0, "right", False)]:
            with self.subTest(start=start, end=end, direction=direction):
                self.observations.reset_mock()
                self.yaw = start, end
                result = verify.authenticate("example", FRAME, response=FRAME, gesture="yaw", direction=direction)
                self.assertEqual(result.passed, expected)

    def test_roll_and_landmark_geometry(self):
        for sign, direction in [(-1, "left"), (1, "right")]:
            self.assertTrue(verify.tilt_matches(10, 10 + sign * 12, direction))
            self.assertFalse(verify.tilt_matches(11, 11 + sign * 12, direction))
            self.assertFalse(verify.tilt_matches(0, -sign * 12, direction))
        points = np.array([[2, 2], [6, 2], [5, 3]])
        self.assertEqual(head_yaw(points), .25)
        # Turning the image in its plane must preserve eye-relative displacement.
        rotation = np.array([[.8, -.6], [.6, .8]])
        self.assertAlmostEqual(head_yaw(points @ rotation.T + [8, 3]), .25)
        with self.assertRaises(ValueError):
            head_yaw(np.zeros((3, 2)))

    def test_snapshot_across_frames(self):
        def replace_after_first(_):
            torch.save(ONE.roll(1), self.path)
            return ONE
        self.embed.side_effect = replace_after_first
        self.assertTrue(self.live().passed)
        self.observations.reset_mock()
        self.assertEqual(verify.authenticate("example", FRAME).reason, "identity")


class Routes(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(enroll, "ENROLL_DIR", folder))
        self.enterContext(patch.object(verify, "ENROLL_DIR", folder))
        self.client = web.app.test_client()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(web.app.config, TRIAL_STATION=False, CHALLENGE_MODE="roll", PAIR_CHECK=False))
        web.challenges.clear()
        self.log = folder / "trials.jsonl"
        self.log.unlink(missing_ok=True)

    def start(self, client=None, **fields):
        return (client or self.client).post("/liveness/start", data=dict(name="example", neutral=file(), **fields)).json

    def finish(self, client=None, **fields):
        return (client or self.client).post("/liveness/verify", data=dict(neutral=file(), response=file(), **fields))

    def test_server_owned_config_and_private_record(self):
        web.app.config.update(CHALLENGE_MODE="yaw", PAIR_CHECK=True, TRIAL_STATION=True)
        issued = self.start(trial="genuine", source_unit="1", opt_in="yes", gesture="roll")
        web.app.config.update(CHALLENGE_MODE="roll", PAIR_CHECK=False)
        decision = Outcome("cross_frame_identity", ["Cross-frame cosine similarity: 0.4900"], [], .49)
        with patch("app.authenticate", return_value=decision) as auth:
            reply = self.finish(gesture="roll", pair_check="0", trial="print")
        self.assertIn("0.4900", reply.text)
        self.assertEqual(issued["gesture"], "yaw")
        self.assertTrue(auth.call_args.kwargs["pair_check"])
        self.assertEqual(auth.call_args.kwargs["gesture"], "yaw")
        row, = load_trials(self.log)
        self.assertEqual((row["kind"], row["reason"], row["liveness"]), ("genuine", "cross_frame_identity", "passed"))
        self.assertEqual((row["challenge_mode"], row["pair_cosine"]), ("yaw", .49))
        self.assertFalse(matches_condition(row, "genuine", "challenge", "camera"))
        self.assertNotIn("example", self.log.read_text())
        legacy = {k:v for k,v in row.items() if k not in {"challenge_mode", "cross_frame_required"}}
        self.assertTrue(matches_condition(legacy, "genuine", "challenge", "camera"))

    def test_cancel_replacement_and_session_isolation(self):
        other = web.app.test_client()
        a, b, c = self.start(), self.start(), self.start(other)
        self.client.post("/liveness/cancel", data={"id": a["id"]})
        other.post("/liveness/cancel", data={"id": b["id"]})
        self.assertEqual(set(web.challenges), {b["id"], c["id"]})
        self.client.post("/liveness/cancel", data={"id": b["id"]})
        self.assertIn("Challenge expired", self.finish().text)
        with patch("app.authenticate", return_value=Outcome("accepted", ["Verified"])) as auth:
            self.assertIn("Verified", self.finish(other).text)
            self.assertIn("Challenge expired", self.finish(other).text)
            self.assertEqual(auth.call_count, 1)
        self.assertFalse(self.log.exists())

    def test_modes_and_input_errors(self):
        self.assertEqual(web.challenge_config("roll", "0"), ("roll", False))
        for args in [("bad", "0"), ("yaw", "no")]:
            with self.assertRaises(ValueError):
                web.challenge_config(*args)
        self.assertIn("choose a photo", self.client.post("/verify").text.lower())
        self.assertIn("Could not read", self.client.post("/verify", data={"photo": (BytesIO(b"invalid"), "x")}).text)
        self.assertIn("32 photos", self.client.post("/enroll", data={"photos":[file() for _ in range(33)]}).text)
        self.assertIsNone(self.client.post("/liveness/start", data={"name":"example"}).json.get("direction"))
        self.assertFalse(self.log.exists())

    def test_private_atomic_enrollment(self):
        path = folder / "parallel.pt"
        self.addCleanup(path.unlink, missing_ok=True)
        with patch("enroll.preprocess", return_value=(ONE, FRAME)), patch("enroll.screen_image", return_value=LOCKED), \
             patch("enroll.get_embedding", return_value=ONE), ThreadPoolExecutor(max_workers=2) as pool:
            result = list(pool.map(lambda _: enroll.enroll_user("parallel", [FRAME]*3)[0], range(2)))
        self.assertEqual(sorted(result), [False, True])
        if os.name == "posix":
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertTrue(torch.equal(verify.load_template(path), ONE))

    def test_alias_handoff_is_one_form_only(self):
        client = web.app.test_client()
        with patch.object(web, "enroll_outcome", return_value=Outcome("enrolled", ["Enrolled."])):
            enrolled = client.post("/enroll", data={"name": "demo42"})
        self.assertIn('action="/liveness"', enrolled.text)
        self.assertIn('name="name" value="demo42"', enrolled.text)
        self.assertNotIn("demo42", enrolled.headers.get("Set-Cookie", ""))
        handoff = client.post("/liveness", data={"name": "demo42"})
        self.assertTrue(handoff.cache_control.no_store)
        self.assertIn('value="demo42"', handoff.text)
        self.assertNotIn("demo42", client.get("/liveness").text)
        self.assertNotIn('value=""><script>', client.post("/liveness", data={"name": '"><script>'}).text)

    def test_rendered_forms(self):
        class Fields(HTMLParser):
            def __init__(self):
                super().__init__()
                self.labels, self.fields, self.ids = set(), [], []
                self.wrapped = self.viewport = False
            def handle_starttag(self, tag, attrs):
                a = dict(attrs)
                if "id" in a:
                    self.ids.append(a["id"])
                if tag == "label":
                    self.wrapped = True
                    self.labels.add(a.get("for"))
                if tag == "meta" and a.get("name") == "viewport":
                    self.viewport = True
                if tag in {"input", "select"} and "hidden" not in a and a.get("type") != "hidden":
                    self.fields.append((a.get("id"), self.wrapped))
            def handle_endtag(self, tag):
                if tag == "label":
                    self.wrapped = False
        for station in [True, False]:
            web.app.config["TRIAL_STATION"] = station
            for url in ["/", "/liveness"]:
                html = self.client.get(url).text
                fields = Fields()
                fields.feed(html)
                self.assertEqual(len(fields.ids), len(set(fields.ids)))
                self.assertTrue(fields.fields and fields.viewport)
                self.assertTrue(all(wrapped or (i and i in fields.labels) for i, wrapped in fields.fields))
                self.assertIn("no liveness", html)
        self.assertLess(html.index("Head-tilt challenge"), html.index("Photo only"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
