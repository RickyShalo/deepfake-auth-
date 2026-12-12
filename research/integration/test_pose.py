"""Camera guide checks using generated images and invented eye positions."""
from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import app as web


def picture(size=(240, 168), fmt="JPEG"):
    stream = BytesIO()
    Image.new("RGB", size, "gray").save(stream, fmt)
    return stream.getvalue()


JPEG = picture()
POINTS = [(72, 66), (120, 102), (114, 105), (75, 125), (109, 136)]


class CameraPose(unittest.TestCase):
    def setUp(self):
        self.client = web.app.test_client()
        self.detect = self.enterContext(patch.object(web.mtcnn, "detect"))
        self.detections([.95])

    def detections(self, confidence, points=POINTS):
        self.detect.return_value = (np.zeros((len(confidence), 4)), np.array(confidence),
                                    np.array([points] * len(confidence), dtype=float))

    def post(self, data=JPEG, *, base="http://localhost", origin=None, header="1",
             mime="image/jpeg", remote="127.0.0.1"):
        response = self.client.post("/camera/pose", base_url=base, data=data, content_type=mime,
                                    headers={"Origin": base if origin is None else origin,
                                             "X-Camera-Guide": header},
                                    environ_overrides={"REMOTE_ADDR": remote})
        self.assertTrue(response.cache_control.no_store)
        self.assertNotIn("Set-Cookie", response.headers)
        return response

    def test_position_clockwise_roll_and_yaw(self):
        for base, remote in [("http://localhost", "127.0.0.1"), ("http://127.0.0.1:5089", "127.0.0.1"),
                             ("http://[::1]:5088", "::1")]:
            result = self.post(base=base, remote=remote).json
            self.assertEqual(set(result), {"state", "x", "y", "span", "roll", "yaw"})
            self.assertEqual(result["state"], "ok")
            self.assertAlmostEqual(result["x"], .4)
            self.assertAlmostEqual(result["y"], .5)
            self.assertAlmostEqual(result["span"], .25)
            self.assertAlmostEqual(result["roll"], 36.86989765)
            self.assertAlmostEqual(result["yaw"], .45)  # (18×48 + 21×36) / 60²
        self.detections([.99], [(72, 102), (120, 66), (78, 105), *POINTS[3:]])
        result = self.post().json
        self.assertAlmostEqual(result["roll"], -36.86989765)
        self.assertAlmostEqual(result["yaw"], -.45)

    def test_face_count_and_unusable_landmarks(self):
        self.detect.return_value = (None, [None], None)
        self.assertEqual(self.post().json, {"state": "missing"})
        for confidence, state in [([.949], "missing"), ([.1, .95], "ok"), ([.95, .99], "multiple")]:
            self.detections(confidence)
            self.assertEqual(self.post().json["state"], state)
        for point in [POINTS[1], (-1, 20), (float("nan"), 20)]:
            self.detections([.99], [point, *POINTS[1:]])
            self.assertEqual(self.post().json, {"state": "missing"})

    def test_local_origin_and_header_required(self):
        for args in (dict(header=""), dict(origin=""), dict(origin="http://localhost:5089"),
                     dict(base="http://example.com"), dict(base="http://localhost.example.com"),
                     dict(remote="192.0.2.1")):
            self.assertEqual(self.post(**args).status_code, 403)
        self.detect.assert_not_called()

    def test_bounded_jpeg_only(self):
        self.assertEqual(self.post(mime="image/png").status_code, 415)
        for data in (b"", b"invalid", picture(fmt="PNG"), JPEG[:100]):
            self.assertEqual(self.post(data).status_code, 400)
        for data in (bytes(256 * 1024 + 1), picture((481, 60)), picture((60, 481))):
            self.assertEqual(self.post(data).status_code, 413)
        self.detect.assert_not_called()
        self.assertEqual(self.post(picture((480, 480))).status_code, 200)

    def test_preview_does_not_decide_or_change_a_challenge(self):
        with self.client.session_transaction() as session:
            session["challenge"] = "active"
        with patch.object(web, "record") as record, patch.object(web, "authenticate") as auth:
            self.assertEqual(self.post().status_code, 200)
            record.assert_not_called()
            auth.assert_not_called()
        with self.client.session_transaction() as session:
            self.assertEqual(dict(session), {"challenge": "active"})

    def test_busy_and_failed_detector_recover(self):
        with web.pose_lock:
            self.assertEqual(self.post().status_code, 429)
        self.detect.assert_not_called()
        self.detect.side_effect = RuntimeError("private message")
        response = self.post()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json, {"state": "unavailable"})
        self.detect.side_effect = None
        self.assertEqual(self.post().json["state"], "ok")
