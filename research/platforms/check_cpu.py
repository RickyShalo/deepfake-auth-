"""Run the two CPU models on constructed inputs and start the app on loopback."""
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.request import urlopen

from PIL import Image
import torch
from werkzeug.serving import make_server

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

        # Bind an unused port so a running demo or macOS AirPlay cannot answer this test.
        from app import app
        with make_server("127.0.0.1", 0, app) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                with urlopen(base + "/", timeout=5) as reply:
                    page = reply.read()
                    assert reply.status == 200
                    assert b'href="/liveness"' in page and b'action="/enroll"' in page
                    assert b'action="/verify"' in page
                with urlopen(base + "/liveness", timeout=5) as reply:
                    assert reply.status == 200 and b'/liveness/verify' in reply.read()
                print("Application and live login pages returned HTTP 200 on localhost.")
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
