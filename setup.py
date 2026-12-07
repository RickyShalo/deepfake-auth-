"""Install from the existing wheel cache and verify the selected local model files."""
import argparse
import os
from importlib.metadata import version
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def check():
    if sys.version_info[:2] != (3, 11):
        raise ValueError("Run the check with the project's Python 3.11 interpreter.")
    builds = {}
    for pin in (ROOT / "requirements.txt").read_text().splitlines():
        name, expected = pin.split("==")
        actual = version(name)
        if name in {"torch", "torchvision"}:
            actual, _, builds[name] = actual.partition("+")
            if builds[name] not in {"", "cpu", "cu121"}:
                raise ValueError(f"Unreviewed build of {name}. See docs/PLATFORMS.md.")
        if actual != expected:
            raise ValueError(f"Install the pinned version of {name} from the local cache.")
    if builds["torch"] != builds["torchvision"]:
        raise ValueError("PyTorch and torchvision must use the same build.")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with TemporaryDirectory() as scratch:
        os.environ["DFA_ENROLL_DIR"] = scratch
        import face_utils  # Verifies MTCNN and FaceNet files before construction.
        from detector_runtime import community_model, incumbent_pipeline, selected_detector
        detector = selected_detector()
        (community_model if detector == "community" else incumbent_pipeline)()
    print(f"Python 3.11, pinned dependencies, MTCNN, FaceNet and {detector} are ready offline.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the current interpreter and model cache only")
    if parser.parse_args().check:
        check()
        return
    uv = shutil.which("uv")
    if not uv:
        raise ValueError("Provide a local uv executable and Python 3.11. See docs/MODELS.md.")
    env = ROOT / ".venv"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not env.exists():
        subprocess.run([uv, "venv", "--offline", "--no-python-downloads", "--python", "3.11", str(env)], check=True)
    if not python.is_file():
        raise ValueError("Existing .venv has no Python interpreter. Select a valid local environment.")
    subprocess.run([str(python), "-c", "import sys; sys.exit(sys.version_info[:2] != (3, 11))"], check=True)
    subprocess.run([uv, "pip", "install", "--offline", "--no-python-downloads", "--only-binary", ":all:",
                    "--python", str(python), "-r", str(ROOT / "requirements.txt")], check=True)
    subprocess.run([str(python), str(Path(__file__).resolve()), "--check"], check=True)


if __name__ == "__main__":
    try:
        main()
    except (ImportError, LookupError, ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Offline setup failed: {error}")
