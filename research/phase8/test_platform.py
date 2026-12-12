"""Camera-free platform checks. No enrollment or participant files needed."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import web, worker


class Platform(unittest.TestCase):
    def test_native_worker_environment(self):
        with patch.dict(os.environ, DFA_ENROLL_DIR="unused", PYTHONPATH="other"):
            env = web.worker_env()
        self.assertNotIn("DFA_ENROLL_DIR", env)
        self.assertEqual(Path(env["PYTHONPATH"]), web.ROOT / ".runtime/phase6/lib")
        self.assertEqual(env["PYTHONIOENCODING"], "utf-8")

    def test_missing_preview_bundle(self):
        with TemporaryDirectory(prefix="preview files ") as tmp, patch.object(worker, "HEADS", Path(tmp)):
            with self.assertRaisesRegex(worker.Invalid, "config.json"):
                worker.verify(check=True)

    def test_worker_after_torch_startup(self):
        # On macOS a fork from the initialized OpenMP runtime could abort before
        # Python even started. Exercise the real launch path on a bare checkout.
        import torch
        torch.ones(1)
        command = [sys.executable, "-B", "-c", "import torch; print('ready')"]
        completed = subprocess.run(command, **web.worker_options(), stdin=subprocess.DEVNULL,
                                   capture_output=True, timeout=30, encoding="utf-8")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "ready")

    def test_shared_memory_failure_is_actionable(self):
        failure = subprocess.CompletedProcess(web.WORKER, -6, "", "OMP: Can't open SHM")
        with patch.object(subprocess, "run", return_value=failure):
            self.assertIn("shared memory", web.preflight())
