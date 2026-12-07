"""Run the two CPU models on constructed inputs and start the app on loopback."""
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.error import URLError
from urllib.request import urlopen

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    with TemporaryDirectory() as scratch:
        os.environ.update(DFA_ENROLL_DIR=scratch, DFA_DETECTOR="community", DFA_DEVICE="cpu",
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", DFA_TRIAL_STATION="0")
        from detector_runtime import screen_image
        from face_utils import get_embedding
        torch.set_num_threads(2)
        result = screen_image(Image.new("RGB", (448, 448), (128, 128, 128)), None)
        vector = get_embedding(torch.zeros(3, 160, 160))
        assert vector.shape == (512,) and torch.isfinite(vector).all() and abs(vector.norm().item() - 1) < 1e-4
        print(platform.system(), platform.machine(), platform.python_version(), torch.__version__,
              f"CPU logit {result.score:.6f}, embedding norm {vector.norm().item():.6f}", flush=True)

        server = subprocess.Popen([sys.executable, "app.py"], cwd=ROOT)
        try:
            deadline = time.monotonic() + 75
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    with urlopen("http://127.0.0.1:5000/", timeout=3) as reply:
                        assert reply.status == 200 and b"Deepfake-aware face login" in reply.read()
                    print("Application home page returned HTTP 200 on localhost.")
                    return
                except URLError:
                    time.sleep(.25)
            raise RuntimeError(f"Application did not start (exit code {server.poll()}).")
        finally:
            server.terminate()
            server.wait(timeout=15)


if __name__ == "__main__":
    main()
