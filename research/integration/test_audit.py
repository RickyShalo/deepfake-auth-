"""Independent Phase 5 checks with fabricated frames, measurements and template."""
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import torch

import app as web
import enroll
import verify
from detector_runtime import Screen, THRESHOLD


def upload():
    data = BytesIO()
    Image.new("RGB", (32, 32)).save(data, "PNG")
    data.seek(0)
    return data, "control.png"


class Review(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict("os.environ", DFA_TRIAL_LOG=str(self.folder / "log.jsonl"),
                                     DFA_DETECTOR="community"))
        self.enterContext(patch("verify.ENROLL_DIR", self.folder))
        self.enterContext(patch("enroll.ENROLL_DIR", self.folder))
        self.enterContext(patch.dict(web.app.config, TRIAL_STATION=False))
        self.enterContext(patch.object(web, "challenges", {}))
        self.owner = torch.zeros(512)
        self.owner[0] = 1
        torch.save(self.owner, self.folder / "control.pt")
        self.client = web.app.test_client()

    def test_bound_configuration_and_first_stop(self):
        # One positive and one negative sign for each movement, expressed in native units.
        motions = [("roll", "left", -12.0), ("roll", "right", 12.0),
                   ("yaw", "left", .25), ("yaw", "right", -.25)]
        clear = Screen("community", -1., THRESHOLD)
        scenarios = product(motions, (True, False), ("pass", "still", "split"))
        for (mode, direction, amount), pair, case in scenarios:
            with self.subTest(mode=mode, direction=direction, pair=pair, case=case):
                web.app.config.update(CHALLENGE_MODE=mode, PAIR_CHECK=pair)
                with patch("app.choice", return_value=direction):
                    self.client.post("/liveness/start", data=dict(name="control", neutral=upload()))
                # After issuance a station setting change must not rewrite this attempt.
                web.app.config.update(CHALLENGE_MODE="yaw" if mode == "roll" else "roll", PAIR_CHECK=not pair)
                motion = 0. if case == "still" else amount
                end = (motion, None) if mode == "roll" else (0., motion)
                poses = [(None, None, 0., 0. if mode == "yaw" else None), (None, None, *end)]
                # Both embeddings match the owner at .8. Their mutual cosine is .28.
                side = self.owner.roll(1)
                vectors = [self.owner] * 2 if case == "pass" else [
                    .8*self.owner + .6*side, .8*self.owner - .6*side]
                with patch("verify.face_observation", side_effect=poses), patch("verify.screen_image", return_value=clear), \
                        patch("verify.get_embedding", side_effect=vectors), patch("app.render_template", wraps=web.render_template) as render:
                    reply = self.client.post("/liveness/verify", data=dict(neutral=upload(), response=upload()))
                view = render.call_args.kwargs["evidence"]
                states = {x.group: x for x in view.checks}
                expected = {"still": "motion", "split": "cross_frame_identity" if pair else "accepted",
                            "pass": "accepted"}[case]
                self.assertEqual((view.reason, view.passed), (expected, expected == "accepted"))
                self.assertEqual(states["Challenge"].value, ("Tilt " if mode == "roll" else "Turn ") + direction)
                self.assertEqual(states["Response"].state, "failed" if case == "still" else "passed")
                self.assertEqual("Pair consistency" in states, pair)
                if pair:
                    status = {"still": "not_evaluated", "split": "failed", "pass": "passed"}
                    self.assertEqual(states["Pair consistency"].state, status[case])
                self.assertIn("Login approved" if view.passed else "Login denied", reply.text)
                self.assertFalse(web.challenges)
        self.assertEqual(list(self.folder.iterdir()), [self.folder / "control.pt"])

    def test_second_frame_incomplete(self):
        # The same first frame clears both gates. Vary only where the second frame stops.
        clear = Screen("community", -1., THRESHOLD)
        for stage in ("location", "screen", "embedding"):
            with self.subTest(stage=stage):
                web.app.config.update(CHALLENGE_MODE="roll", PAIR_CHECK=True)
                self.client.post("/liveness/start", data=dict(name="control", neutral=upload()))
                missing = RuntimeError("internal-only")
                face = (None, None, 0., None)
                with patch("verify.face_observation", side_effect=[face, missing if stage == "location" else face]), \
                        patch("verify.screen_image", side_effect=[clear, missing if stage == "screen" else clear]), \
                        patch("verify.get_embedding", side_effect=[self.owner, missing]), \
                        patch("app.render_template", wraps=web.render_template) as render:
                    reply = self.client.post("/liveness/verify", data=dict(neutral=upload(), response=upload()))
                view = render.call_args.kwargs["evidence"]
                self.assertFalse(view.passed)
                self.assertNotIn("internal-only", reply.text)
                self.assertTrue(reply.cache_control.no_store)
                checks = {x.group: x.state for x in view.checks if x.slot == "Response"}
                unavailable = {"location": "Face localization", "screen": "Synthetic screening",
                               "embedding": "Identity"}[stage]
                self.assertEqual(checks[unavailable], "unavailable")
                self.assertTrue(all(x.state == "passed" for x in view.checks if x.slot == "Start"))
                for check in view.checks:
                    if check.group in {"Response", "Pair consistency"}:
                        self.assertEqual(check.state, "not_evaluated")
                self.assertNotIn("failed", checks.values())
                self.assertNotIn("Directed change", reply.text)
        self.assertEqual(list(self.folder.iterdir()), [self.folder / "control.pt"])

    def test_storage_lookup_error_before_measurements(self):
        frame = Image.new("RGB", (32, 32))
        with patch.object(Path, "is_file", side_effect=OSError("unpublished")):
            outcome = verify.authenticate("control", frame)
        view = web.explain("photo", outcome)
        self.assertEqual(view.reason, "template_unavailable")
        self.assertEqual(view.checks[0].state, "unavailable")
        self.assertTrue(all(check.state == "not_evaluated" for check in view.checks[1:-1]))
        with patch.object(Path, "exists", side_effect=OSError("unpublished")):
            registration = web.explain("enroll", enroll.enroll_outcome("control", [frame]))
        self.assertFalse(registration.passed)
        self.assertEqual(registration.reason, "storage_unavailable")
        self.assertNotIn("unpublished", str((view, registration)))

    def test_transient_yaw_before_screen_outage(self):
        web.app.config.update(CHALLENGE_MODE="yaw", PAIR_CHECK=False)
        self.client.post("/liveness/start", data=dict(name="control", neutral=upload(), trial="genuine"))
        with patch("verify.face_observation", return_value=(None, None, 1.5, .125)), \
                patch("verify.screen_image", side_effect=OSError("unpublished")):
            reply = self.client.post("/liveness/verify", data=dict(neutral=upload(), response=upload()))
        self.assertIn("+0.1250", reply.text)
        self.assertNotIn("unpublished", reply.text)
        row = json.loads((self.folder / "log.jsonl").read_text())
        self.assertFalse(row["passed"])
        self.assertEqual(row["liveness"], "not_evaluated")
        frame, = row["frames"]
        self.assertEqual(set(frame), {"size", "reason"})
        self.assertNotIn("name", row)
