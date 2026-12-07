"""Prepare verified model files, check the environment or install from an offline wheel cache."""
import argparse
import os
from importlib.metadata import version
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def prepare_models():
    import torch
    from detector_runtime import MODEL_DIR, verify_digest

    # The four model records in the audited install manifest apply to every OS.
    manifest = ROOT / "docs/install-macos-arm64-cp311.txt"
    destinations = {"community": MODEL_DIR, "torch": Path(torch.hub.get_dir()).parent}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name, url = line.split()
        category, relative = name.split("/", 1)
        if category not in destinations:
            continue
        path = destinations[category] / relative
        if path.exists():
            verify_digest(path, digest)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            part = Path(tmp.name)
        try:
            with urlopen(url, timeout=120) as response, part.open("wb") as out:
                shutil.copyfileobj(response, out)
            verify_digest(part, digest)
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
    print("Default model files verified.")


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
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--models", action="store_true", help="download missing public default model files and verify their SHA-256")
    options.add_argument("--check", action="store_true", help="check the current interpreter and model cache only")
    args = parser.parse_args()
    if args.models:
        prepare_models()
        return
    if args.check:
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
        sys.exit(f"Setup failed: {error}")
