"""Exercise the preview boundary independently of camera and model availability."""
import unittest
from unittest.mock import patch

from flask import Flask

from . import web


def station(error=None, port=5088):
    app = Flask(__name__, template_folder=str(web.ROOT / "templates"))
    app.add_url_rule("/", "index", lambda: "Login")
    web.install(app, error, port=port)
    return app


def send(client, action, token="", origin="http://localhost"):
    return client.post("/observer/" + action, headers={"Origin": origin, "X-Attempt": token}, json={})


class Boundary(unittest.TestCase):
    def setUp(self):
        app = station()
        self.a = app.test_client()
        self.b = app.test_client()
        self.original_worker = web.run_worker
        self.worker = self.enterContext(patch.object(web, "run_worker", return_value={"rows": []}))

    def begin(self):
        return send(self.a, "begin").json["id"]

    def test_session_one_use_and_cancel(self):
        token = self.begin()
        self.assertEqual(send(self.b, "replay", token).status_code, 409)
        send(self.b, "cancel", token)
        self.assertEqual(send(self.a, "replay", token).status_code, 200)
        self.assertEqual(send(self.a, "replay", token).status_code, 409)
        token = self.begin()
        send(self.a, "cancel", token)
        self.assertEqual(send(self.a, "replay", token).status_code, 409)
        self.worker.assert_called_once()

    def test_independent_stations(self):
        other = station(port=5089)
        self.assertNotEqual(self.a.application.config["SESSION_COOKIE_NAME"], other.config["SESSION_COOKIE_NAME"])
        first = send(self.a, "begin")
        second = send(other.test_client(), "begin")
        self.assertNotEqual(first.headers["Set-Cookie"].split("=")[0], second.headers["Set-Cookie"].split("=")[0])

    def test_clock_and_fresh_start(self):
        token = self.begin()
        new = self.begin()
        self.assertNotEqual(new, token)
        self.assertEqual(send(self.a, "replay", token).status_code, 409)
        with patch.object(web, "monotonic", return_value=float("inf")):
            self.assertEqual(send(self.a, "replay", new).status_code, 409)
        self.worker.assert_not_called()

    def test_in_flight_cancellation(self):
        token = self.begin()
        def interrupted(attempt, body):
            send(self.a, "cancel", token)
            self.assertTrue(attempt.cancelled)
            return {"rows": ["discard me"]}
        self.worker.side_effect = interrupted
        response = send(self.a, "replay", token)
        self.assertEqual(response.status_code, 409)
        self.assertNotIn("rows", response.json)

    def test_errors_and_privacy(self):
        self.assertEqual(send(self.a, "begin", origin="http://other").status_code, 403)
        with patch.object(web, "LIMIT", 1):
            self.assertEqual(send(self.a, "begin").status_code, 413)
        self.worker.side_effect = OSError("private input")
        token = self.begin()
        response = send(self.a, "replay", token)
        self.assertEqual(response.status_code, 503)
        self.assertTrue(response.cache_control.no_store)
        self.assertNotIn("private input", response.text)
        self.assertEqual(send(self.a, "replay", token).status_code, 409)

    def test_missing(self):
        client = station("Restore verified assets.").test_client()
        page = client.get("/observer")
        self.assertTrue(page.cache_control.no_store)
        self.assertIn("Observer unavailable", page.text)
        self.assertNotIn("observer.js", page.text)
        self.assertEqual(send(client, "begin").status_code, 503)
        self.worker.assert_not_called()

    def test_failed_preflight_reports_unavailable(self):
        with patch.object(web.subprocess, "run") as run:
            run.return_value.returncode = 1
            run.return_value.stdout = "Restore the verified model."
            self.assertEqual(web.preflight(), "Restore the verified model.")

    def test_worker_deadline_reaps_process(self):
        # Bypass the route mock only to exercise the timeout cleanup branch.
        self.worker.side_effect = self.original_worker
        with patch.object(web.subprocess, "Popen") as spawn:
            proc = spawn.return_value.__enter__.return_value
            proc.communicate.side_effect = [web.subprocess.TimeoutExpired("worker", 20), (b"", b"")]
            token = self.begin()
            self.assertEqual(send(self.a, "replay", token).status_code, 422)
            proc.kill.assert_called_once()
            self.assertEqual(proc.communicate.call_count, 2)
            self.assertEqual(send(self.a, "replay", token).status_code, 409)
