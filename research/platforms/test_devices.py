"""Backend selection checks without requiring an accelerator."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from detector_runtime import community_device


class DeviceSelection(unittest.TestCase):
    def test_selection(self):
        cases = [
            (None, True, True, "cpu"), ("auto", False, False, "cpu"),
            ("auto", True, False, "cuda"), ("auto", False, True, "mps"),
            ("mps", False, True, "mps"), ("cuda", True, False, "cuda"),
            ("cuda", False, True, None), ("mps", True, False, None), ("unknown", True, True, None),
        ]
        for requested, cuda, mps, expected in cases:
            with self.subTest(requested=requested, cuda=cuda, mps=mps), patch.dict(os.environ), \
                 patch("torch.cuda.is_available", return_value=cuda), \
                 patch("torch.backends.mps.is_available", return_value=mps):
                os.environ.pop("DFA_DEVICE", None)
                if requested is not None:
                    os.environ["DFA_DEVICE"] = requested
                if expected is None:
                    with self.assertRaises(ValueError):
                        community_device()
                else:
                    self.assertEqual(community_device(), expected)


if __name__ == "__main__":
    unittest.main()
