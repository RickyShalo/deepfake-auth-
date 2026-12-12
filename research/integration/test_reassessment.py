"""Boundary, storage, localization and pixel controls. No operator data or camera."""
from contextlib import nullcontext
from io import BytesIO
import json
from math import inf, nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import app as web
import detector_runtime as detector
import enroll
import face_utils as face
import verify


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(4)

    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("enroll.ENROLL_DIR", self.folder))
        self.enterContext(patch("verify.ENROLL_DIR", self.folder))
        self.enterContext(patch.dict("os.environ", DFA_TRIAL_LOG=str(self.folder / "trial.jsonl"),
                                     DFA_DETECTOR="community", DFA_DEVICE="cpu"))
        self.enterContext(patch.dict(web.app.config, TESTING=True, TRIAL_STATION=False))
        self.client = web.app.test_client()
        self.image = Image.new("RGB", (64, 64))
        self.owner = torch.eye(1, 512)[0]
        self.template = self.folder / "fixture.pt"
        torch.save(self.owner, self.template)
        self.clear = detector.Screen("community", -1.25, detector.THRESHOLD)

    def upload(self):
        buf = BytesIO()
        self.image.save(buf, "PNG")
        buf.seek(0)
        return buf, "fixture.png"

    def test_undefined_measurement_is_never_an_upright_pose(self):
        for dx, edge in [(0., 60.), (inf, 60.), (float("nan"), 60.), (2., inf), (2., 1.)]:
            points = np.array([[[1., 2.], [1.+dx, 2.], [3., 5.], [1., 4.], [4., 4.]]])
            detection = (np.array([[1., 1., edge, 60.]]), np.array([.95]), points)
            with self.subTest(dx=dx, edge=edge), patch.object(face.mtcnn, "detect", return_value=detection), \
                    patch("verify.screen_image", return_value=self.clear) as screen, \
                    patch("verify.get_embedding", return_value=self.owner):
                out = verify.authenticate("fixture", self.image, response=self.image, direction="left")
                self.assertEqual(out.reason, "localization")
                self.assertNotIn("tilt_degrees", out.frames[0])
                screen.assert_not_called()

    def test_localization_confidence_and_multiplicity(self):
        boxes = np.array([[1., 1., 60., 60.]]*2)
        points = np.array([[[1., 2.], [3., 2.], [3., 5.], [1., 4.], [4., 4.]]]*2)
        below = nextafter(.95, 0.)
        for probs in [[.95, below], [below, below], [.95, .95], [inf, below],
                      [1.01, below], [float("nan"), .95], [-.01, .95]]:
            with self.subTest(probs=probs), patch.object(face.mtcnn, "detect",
                                                         return_value=(boxes, np.array(probs), points)):
                if probs == [.95, below]:
                    self.assertEqual(face.face_observation(self.image)[2], 0.)
                else:
                    with self.assertRaises(ValueError):
                        face.face_observation(self.image)

    def test_template_compatibility_and_sparse_rejection(self):
        with patch("verify.face_observation", return_value=(None, self.image, 0., None)), \
                patch("verify.screen_image", return_value=self.clear), \
                patch("verify.get_embedding", return_value=self.owner):
            for new_format in (True, False):
                torch.save(self.owner, self.template, _use_new_zipfile_serialization=new_format)
                self.assertTrue(verify.authenticate("fixture", self.image).passed)
            torch.save(self.owner.to_sparse(), self.template)
            result = verify.authenticate("fixture", self.image)
            self.assertEqual(result.reason, "template_unavailable")
            self.assertNotIn("cosine", result.frames[0])

    def test_completed_enrollment_survives_unavailable_trial_storage(self):
        # Valid decisions cannot be hidden by a subsequent optional append failure.
        vectors = torch.eye(3, 512)
        with patch.dict("os.environ", DFA_TRIAL_LOG=str(self.folder)), \
                patch("enroll.preprocess", return_value=(None, self.image)), \
                patch("enroll.screen_image", return_value=self.clear), \
                patch("enroll.get_embedding", side_effect=list(vectors)):
            page = self.client.post("/enroll", data=dict(name="new", photos=[self.upload() for _ in vectors],
                                                         trial="genuine"))
        self.assertEqual(page.status_code, 200)
        self.assertTrue(page.cache_control.no_store)
        self.assertIn("Enrollment complete", page.text)
        self.assertIn("recording could not be confirmed", page.text)
        self.assertNotIn("Local trial ID", page.text)
        self.assertNotIn(str(self.folder), page.text)
        expected = torch.nn.functional.normalize(vectors.mean(dim=0), dim=0)
        self.assertTrue(torch.equal(verify.load_template(self.folder / "new.pt"), expected))

    def test_private_checklist_not_cached_and_damaged_log_not_counted(self):
        web.app.config["TRIAL_STATION"] = True
        self.assertTrue(self.client.get("/trials").cache_control.no_store)
        path = self.folder / "trial.jsonl"
        legacy = dict(id="historical", kind="genuine", detector="community", route="challenge",
                      acquisition="camera", passed=False, reason="motion", frames=[{}, {}])

        def unavailable(file, payload):
            file.write_text(payload)
            reply = self.client.get("/trials")
            self.assertEqual(reply.status_code, 503)
            self.assertNotIn(str(file), reply.text)
            self.assertEqual(file.read_text(), payload)

        for damaged in ('{"id":', '{}', 'null', '[]', '{"id":"1","kind":"genuine","reason":"accepted"}',
                        json.dumps(dict(legacy, id=[])), json.dumps(dict(legacy, frames=[None]))):
            with self.subTest(row=damaged):
                unavailable(path, damaged)
        path.write_text(json.dumps(legacy))
        self.assertIn("1 recorded / 2 requested", self.client.get("/trials").text)
        for name in ("availability.json", "annotations.json"):
            notes = self.folder / name
            unavailable(notes, "null")
            if name == "annotations.json":
                for damaged in (None, {}, {"observed_kind": [], "note": "example"}):
                    unavailable(notes, json.dumps({"historical": damaged}))
            notes.write_text("{}")
        self.assertIn("1 recorded / 2 requested", self.client.get("/trials").text)

    def test_enrollment_cleanup_cannot_change_publication_result(self):
        cases = [(None, "enrolled"), (FileExistsError, "enrollment_rejected"), (PermissionError, "storage_unavailable")]
        for index, (failure, expected) in enumerate(cases):
            name = f"mock{index}"
            link = patch("enroll.os.link", side_effect=failure) if failure else nullcontext()
            with self.subTest(reason=expected), patch("enroll.preprocess", return_value=(None, self.image)), \
                    patch("enroll.screen_image", return_value=self.clear), patch("enroll.get_embedding", return_value=self.owner), \
                    patch("enroll.os.unlink", side_effect=PermissionError("private path")), link, \
                    patch("app.explain", wraps=web.explain) as explain:
                reply = self.client.post("/enroll", data=dict(name=name, photos=[self.upload() for _ in range(3)]))
                self.assertEqual(explain.call_args.args[1].reason, expected)
                self.assertEqual((self.folder / f"{name}.pt").exists(), failure is None)
                self.assertIn("temporary biometric file may remain", reply.text)
                self.assertNotIn("private path", reply.text)

    def test_near_boundary_verdict_check_and_transcript(self):
        for value in [.60, nextafter(.60, 0.), nextafter(.60, inf)]:
            with self.subTest(value=value), patch("verify.face_observation", return_value=(None, self.image, 0., None)), \
                    patch("verify.screen_image", return_value=self.clear), patch("verify.get_embedding", return_value=self.owner), \
                    patch("verify.cosine_similarity", return_value=torch.tensor(value, dtype=torch.float64)):
                page = self.client.post("/verify", data=dict(name="fixture", photo=self.upload()))
                self.assertIn("Photo test passed" if value >= .60 else "Photo test failed", page.text)
                if value != .60:
                    self.assertIn(f"{value} cosine", page.text)
                    self.assertIn(f"Cosine similarity: {value}", page.text)
        for name, limit in [("community", detector.THRESHOLD), ("incumbent", .5)]:
            for value in [nextafter(limit, 0.), limit, nextafter(limit, inf)]:
                screen = detector.Screen(name, value, limit)
                self.assertEqual(screen.rejected, value >= limit)
                self.assertIn(str(value), screen.describe())

    def test_motion_and_pair_close_calls(self):
        for gesture, minimum in [("roll", 12.), ("yaw", .25)]:
            for value in [nextafter(minimum, 0.), minimum]:
                end = (-value, None) if gesture == "roll" else (0., value)
                pair = nextafter(.5, 0.)
                with self.subTest(gesture=gesture, value=value), \
                        patch("verify.face_observation", side_effect=[(None, None, 0., 0.), (None, None, *end)]), \
                        patch("verify.screen_image", return_value=self.clear), patch("verify.get_embedding", return_value=self.owner), \
                        patch("verify.cosine_similarity", side_effect=torch.tensor([.8, .8, pair], dtype=torch.float64)):
                    out = verify.authenticate("fixture", self.image, response=self.image, gesture=gesture,
                                              direction="left", pair_check=True)
                    self.assertEqual(out.reason, "motion" if value < minimum else "cross_frame_identity")
                    self.assertIn(str(pair), out.messages[-1])
                    if value < minimum:
                        self.assertIn(str(value), out.messages[-2])

    def test_check_and_transcript_keep_both_sides_of_logit_cutoff(self):
        limit = detector.THRESHOLD
        # Includes adjacent Python floats and the two neighboring float32 logits.
        values = {limit, nextafter(limit, -inf), nextafter(limit, inf),
                  float(np.float32(limit)), float(np.nextafter(np.float32(limit), np.float32(inf)))}
        adjacent = values.copy()
        values.update(limit + i * 1e-7 for i in range(-500, 501))
        with patch("verify.face_observation", return_value=(None, self.image, 0., None)), \
                patch("verify.screen_image") as screen, patch("verify.get_embedding", return_value=self.owner), \
                patch("verify.load_template", return_value=self.owner):
            for value in sorted(values):
                screen.return_value = detector.Screen("community", value, limit)
                outcome = verify.authenticate("fixture", self.image)
                row = web.explain("photo", outcome).checks[2]
                message = next(m for m in outcome.messages if m.startswith("Community Forensics"))
                shown = float(message.split()[4])
                self.assertEqual(outcome.passed, value < limit)
                self.assertEqual(row.state, "passed" if outcome.passed else "failed")
                self.assertEqual(float(row.value.split()[0]) < limit, outcome.passed)
                self.assertEqual(shown < limit, outcome.passed)
                self.assertIn(str(limit), message)
                if value in adjacent:
                    page = self.client.post("/verify", data=dict(name="fixture", photo=self.upload()))
                    self.assertIn(row.value, page.text)
                    self.assertIn(message, page.text)

    def test_real_processor_color_equivalence_and_rgb_copy_count(self):
        # Only the box and landmarks are supplied. Exercise the real crop,
        # tensor extraction, color conversion and full-frame forensic model.
        y, x = np.indices((184, 192), dtype=np.uint8)
        control = Image.fromarray(np.stack((x, y, x ^ y), axis=-1))
        detection = (np.array([[24., 20., 168., 164.]]), np.array([.99]),
                     np.array([[[65., 68.], [125., 70.], [97., 90.], [72., 117.], [115., 117.]]]))
        with patch.object(face.mtcnn, "detect", return_value=detection):
            for mode in ("RGB", "RGBA", "L", "CMYK"):
                source = control.convert(mode)
                before = source.tobytes()
                rgb = source.convert("RGB")
                with self.subTest(mode=mode), patch.object(source, "convert", wraps=source.convert) as convert:
                    tensor, crop, roll, yaw = face.face_observation(source, yaw=True)
                    screen = detector.screen_image(source, crop)
                    if mode == "RGB":
                        convert.assert_not_called()
                    expected, fallback, angle, turn = face.face_observation(rgb, yaw=True)
                    self.assertTrue(torch.equal(tensor, expected))
                    self.assertEqual((crop.tobytes(), roll, yaw), (fallback.tobytes(), angle, turn))
                    self.assertEqual(screen, detector.screen_image(rgb, fallback))
                    self.assertEqual(source.tobytes(), before)
