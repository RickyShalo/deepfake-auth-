"""Pixel, isolation, localization and frozen implementation controls."""
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from facenet_pytorch.models.inception_resnet_v1 import get_torch_home
import numpy as np
from PIL import Image
import torch

from research.perceptual import encoder
from research.sensory.contrast import contrast_view


ROOT = Path(__file__).resolve().parents[2]


class EncoderTests(unittest.TestCase):
    def test_shared_original_detection_and_before_standardization(self):
        pixels = np.random.default_rng(11).integers(0, 256, (184, 190, 4), dtype=np.uint8)
        original = Image.fromarray(pixels, "RGBA")
        detector = Mock(image_size=160, margin=12, min_face_size=20)
        detector.detect.return_value = (
            np.array([[1, 2, 4, 7], [2, 12, 76, 86]]),
            np.array([0.94, 0.95]), np.zeros((2, 5, 2)))
        # A 74-pixel box gives three pixels of margin on each side, clipped at x=0.
        crop = original.convert("RGB").crop((0, 9, 79, 89)).resize((160, 160), Image.Resampling.BILINEAR)
        def ordinary(view):
            tensor = torch.tensor(np.asarray(view)).permute(2, 0, 1).float()
            return ((tensor - 127.5) / 128).unsqueeze(0)
        raw, adapted = ordinary(crop), ordinary(contrast_view(crop))
        self.assertFalse(torch.equal(raw, adapted))
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                identity = Mock(return_value=torch.ones((1, 512)) / np.sqrt(512))
                detector.detect.reset_mock()
                with patch.object(encoder, "models", return_value=(detector, identity)):
                    result = encoder.encode(original, reverse=reverse)
                self.assertEqual(result.reason, "ok")
                detector.detect.assert_called_once()
                detector_input = detector.detect.call_args.args[0]
                self.assertEqual(detector_input.mode, "RGB")
                np.testing.assert_array_equal(np.asarray(detector_input), pixels[:, :, :3])
                expected = (adapted, raw) if reverse else (raw, adapted)
                self.assertEqual(len(identity.call_args_list), 2)
                for call, tensor in zip(identity.call_args_list, expected):
                    torch.testing.assert_close(call.args[0], tensor, atol=0, rtol=0)
                np.testing.assert_array_equal(np.asarray(original), pixels)

    def test_common_localization_failure_reasons(self):
        original = Image.new("L", (81, 73))
        detector = Mock(image_size=160, margin=12, min_face_size=20)
        identity = Mock()
        for reason, detection in (
            ("no_face", (None, [None], None)),
            ("low_confidence", (np.ones((1, 4)), np.array([0.949]), np.zeros((1, 5, 2)))),
            ("multiple_faces", (np.ones((2, 4)), np.array([0.95, 0.96]), np.zeros((2, 5, 2)))),
            ("invalid_eye_landmarks", (np.ones((1, 4)), np.ones(1), np.full((1, 5, 2), np.nan))),
        ):
            with self.subTest(reason=reason), patch.object(encoder, "models", return_value=(detector, identity)):
                detector.detect.return_value = detection
                result = encoder.encode(original)
                self.assertEqual(result.reason, reason)
                self.assertIsNone(result.a)
                self.assertIsNone(result.b)
                self.assertIsNone(result.a_ms)
                self.assertIsNone(result.b_ms)
                self.assertGreater(result.localize_ms, 0)
                identity.assert_not_called()
        detector.detect.reset_mock()
        with patch.object(encoder, "models", return_value=(detector, identity)):
            self.assertEqual(encoder.encode(Image.new("RGB", (14, 35))).reason, "too_small")
        detector.detect.assert_not_called()

    def test_enrollment_arithmetic_and_score_match_shipped(self):
        vectors = torch.eye(3)
        expected = torch.full((3,), 1 / np.sqrt(3))
        actual = encoder.template(list(vectors))
        torch.testing.assert_close(actual, expected)
        self.assertAlmostEqual(encoder.cosine(actual, vectors[0]), 1 / np.sqrt(3), places=6)
        with self.assertRaises(ValueError):
            encoder.template([vectors[0]] * 2)
        with self.assertRaises(ValueError):
            encoder.template([vectors[0], -vectors[0], torch.zeros(3)])

    @unittest.skipUnless((Path(get_torch_home()) / "checkpoints/20180402-114759-vggface2.pt").is_file(),
                         "Offline VGGFace2 weights required for shipped parity")
    @unittest.skipUnless((ROOT / "demo/rejected_fake.png").is_file(), "Historical image excluded")
    def test_real_models_shipped_parity_on_documented_generated_portrait(self):
        from detector_runtime import community_model, incumbent_pipeline

        # Separate import leaves the station's configured enrollment path alone.
        spec = importlib.util.spec_from_file_location("shipped_face_control", ROOT / "face_utils.py")
        shipped = importlib.util.module_from_spec(spec)
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(4)
        with TemporaryDirectory() as tmp, patch.dict(os.environ, DFA_ENROLL_DIR=tmp):
            spec.loader.exec_module(shipped)
            with Image.open(ROOT / "demo/rejected_fake.png") as image:
                original = image.tobytes()
                reference_face, _, _, _ = shipped.face_observation(image)
                expected = shipped.get_embedding(reference_face)
                forensic_state = (community_model.cache_info(), incumbent_pipeline.cache_info())
                forward = encoder.encode(image)
                reverse = encoder.encode(image, reverse=True)
                self.assertEqual(forensic_state, (community_model.cache_info(), incumbent_pipeline.cache_info()))
                self.assertEqual(original, image.tobytes())
            self.assertFalse(list(Path(tmp).iterdir()))
        self.assertEqual(forward.reason, "ok")
        torch.testing.assert_close(expected, forward.a, rtol=0, atol=0)
        torch.testing.assert_close(expected, reverse.a, rtol=0, atol=0)
        torch.testing.assert_close(forward.b, reverse.b, rtol=0, atol=0)
        self.assertEqual(forward.b.shape, (512,))
        self.assertAlmostEqual(forward.b.norm().item(), 1, places=6)
        self.assertFalse(torch.equal(forward.a, forward.b))
        for model in encoder.models():
            self.assertFalse(model.training)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
