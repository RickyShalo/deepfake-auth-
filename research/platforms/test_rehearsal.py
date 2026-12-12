"""Exercise a locked-down Windows checkout without needing a face or a model."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from research.engineering import regression


class Rehearsal(unittest.TestCase):
    def test_symlink_denied(self):
        with TemporaryDirectory(prefix="demo with spaces ") as temp:
            root = Path(temp)
            (root / "explanation.py").touch()
            models = Path(".runtime/development/community")
            (root / models).mkdir(parents=True)
            for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
                (root / models / name).write_bytes(name.encode())
            for extra in (Path("samples/enroll.png"), Path("enrollments/control.pt"),
                          Path("statics/unrelated.js"), models / "unrelated.json"):
                (root / extra).parent.mkdir(parents=True, exist_ok=True)
                (root / extra).touch()

            with patch.multiple(regression, ROOT=root, APP=("explanation.py",)), \
                    patch.object(Path, "symlink_to", side_effect=PermissionError):
                with regression.isolated() as (work, _):
                    self.assertTrue((work / "explanation.py").is_file())
                    for name in regression.MODELS:
                        self.assertEqual((work / models / name).read_bytes(), name.encode())
                    self.assertEqual({p.relative_to(work) for p in work.rglob("*") if p.is_file()},
                                     {Path("explanation.py"), *(models / name for name in regression.MODELS)})
                self.assertFalse(work.exists())
