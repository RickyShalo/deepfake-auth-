"""Offline checks for integrity failures in a transferred kit."""
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class Integrity(unittest.TestCase):
    def test_kit(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            wheels = root / "kit/wheels"
            wheels.mkdir(parents=True)
            file = wheels / "control.whl"
            file.write_bytes(b"control")
            manifest = root / "manifest"
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            manifest.write_text(f"{digest}  wheels/control.whl  https://example.invalid/control.whl\n")
            cmd = [sys.executable, str(Path(__file__).with_name("offline_kit.py")), str(manifest), str(root/"kit")]
            def check(expected):
                run = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(run.returncode == 0, expected, run.stderr)
            check(True)
            extra = wheels / "extra.whl"
            extra.touch()
            check(False)
            extra.unlink()
            file.write_bytes(b"changed")
            check(False)


if __name__ == "__main__":
    unittest.main()
