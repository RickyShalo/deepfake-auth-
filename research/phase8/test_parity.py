"""Compare login outcomes and rendered evidence across opt-in preview states."""
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from flask import template_rendered
from PIL import Image
import torch

from research.engineering.regression import ENV, ROOT
from research.phase8 import web

CONTROLS = tuple(ROOT / "samples" / f"{name}.png" for name in ("enroll", "enroll2", "enroll3", "probe"))


def upload(data):
    return BytesIO(data), "frame.png"


@unittest.skipUnless(all(path.is_file() for path in CONTROLS),
                     "requires the separately authorized milestone digital controls")
class LoginParity(unittest.TestCase):
    def test_login_parity(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, **ENV,
                DFA_ENROLL_DIR=tmp, DFA_TRIAL_LOG=str(Path(tmp) / "unused")):
            import enroll
            import verify
            # A different suite may already have imported both modules.
            with patch.object(enroll, "ENROLL_DIR", Path(tmp)), patch.object(verify, "ENROLL_DIR", Path(tmp)):
                old = torch.get_num_threads()
                self.addCleanup(torch.set_num_threads, old)
                torch.set_num_threads(2)
                baseline = self.exercise("disabled", Path(tmp))
                for mode in ("enabled", "missing", "failure"):
                    with self.subTest(mode=mode):
                        self.assertEqual(self.exercise(mode, Path(tmp)), baseline)
                self.assertFalse((Path(tmp) / "unused").exists())

    def exercise(self, mode, folder):
        from detector_runtime import Screen, THRESHOLD

        # A fresh app avoids registering new routes on a running Flask instance.
        spec = spec_from_file_location("app", ROOT / "app.py")
        station = module_from_spec(spec)
        spec.loader.exec_module(station)
        app = station.app
        if mode != "disabled":
            web.install(app, unavailable="Missing model" if mode == "missing" else None)
        client = app.test_client()
        evidence = []

        def rendered(sender, template, context, **kwargs):
            if template.name == "result.html":
                evidence.append((context["outcome"], context["evidence"]))

        def post(path, who=client, **kwargs):
            reply = who.post(path, buffered=True, **kwargs)
            reply.request.input_stream.close()  # Werkzeug may spool large multipart controls.
            return reply

        def check(reply, reason):
            self.assertEqual(reply.status_code, 200)
            self.assertTrue(reply.cache_control.no_store)
            self.assertEqual(evidence[-1][0].reason, reason)
            self.assertIn('<article class="report card">', reply.text)
            evidence[-1] += (reply.text.split("<article", 1)[1].split("</article>", 1)[0],)

        first, second, third, probe = (path.read_bytes() for path in CONTROLS)

        def start():
            return post("/liveness/start", data=dict(name="demo", neutral=upload(first))).json["id"]

        def finish(who=client, neutral=first):
            return post("/liveness/verify", who, data=dict(neutral=upload(neutral), response=upload(first)))

        with template_rendered.connected_to(rendered, app), patch.object(station, "choice", return_value="right"), \
                patch.object(web, "run_worker", return_value={"error": "Observer unavailable."}) as worker:
            # Authorized local controls exercise the actual pretrained login models.
            pictures = [upload(p) for p in (first, second, third)]
            check(post("/enroll", data=dict(name="demo", photos=pictures)), "enrolled")
            check(post("/verify", data=dict(name="demo", photo=upload(probe))), "accepted")
            start()
            headers = {"Origin": "http://localhost"}
            attempt = post("/observer/begin", json={}, headers=headers)
            if mode == "disabled":
                self.assertEqual(attempt.status_code, 404)
            elif mode == "missing":
                self.assertEqual(attempt.status_code, 503)
            else:
                headers["X-Attempt"] = attempt.json["id"]
                if mode == "failure":
                    failure = post("/observer/replay", json={}, headers=headers)
                    self.assertEqual(failure.status_code, 422)
                else:
                    self.assertEqual(post("/observer/cancel", json={}, headers=headers).status_code, 204)
            check(finish(app.test_client()), "invalid_challenge")
            check(finish(), "motion")
            check(finish(), "invalid_challenge")
            start()
            check(finish(neutral=second), "invalid_challenge")
            start()
            with patch.object(station, "monotonic", return_value=float("inf")):
                check(finish(), "invalid_challenge")
            post("/liveness/cancel", data={"id": start()})
            check(finish(), "invalid_challenge")

            # Deterministic gate controls use fabricated model outputs.
            ref = torch.load(folder / "demo.pt", map_location="cpu", weights_only=True)
            picture = Image.new("RGB", (32, 32))
            for reason in ("accepted", "identity", "synthetic_screen"):
                start()
                value = THRESHOLD if reason == "synthetic_screen" else -1.
                with patch("verify.face_observation", side_effect=[(ref, picture, a, None) for a in (0, 13)]), \
                        patch("verify.screen_image", side_effect=[Screen("community", s, THRESHOLD) for s in (-1., value)]), \
                        patch("verify.get_embedding", side_effect=[ref, -ref if reason == "identity" else ref]):
                    check(finish(), reason)
            self.assertEqual(worker.call_count, int(mode == "failure"))
            self.assertFalse(station.challenges)
            (folder / "demo.pt").unlink()
            return evidence
