"""Fetch a reviewed manifest inside Lima, or verify a transferred kit offline on any target."""
import argparse
import hashlib
import os
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from urllib.request import urlopen


def verify(path, expected):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("kit", type=Path)
    parser.add_argument("--fetch", action="store_true", help="download missing files inside the dedicated guest")
    args = parser.parse_args()
    if args.fetch:
        mounts = Path("/proc/mounts").read_text().splitlines()
        if any(line.split()[2] in {"9p", "virtiofs", "fuse.sshfs"} for line in mounts):
            raise ValueError("Host mounts must be disabled.")
        if any(os.getenv(k) for k in os.environ if k.lower() in
               {"http_proxy", "https_proxy", "all_proxy", "ssh_auth_sock"}):
            raise ValueError("Disable proxy and credential forwarding.")
    seen = set()
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        digest, name, url = line.split()
        relative = PurePosixPath(name)
        if (not re.fullmatch("[a-f0-9]{64}", digest) or not re.fullmatch(r"[A-Za-z0-9._/+%-]+", name)
                or relative.is_absolute() or ".." in relative.parts or relative.parts[0] not in
                {"wheels", "community", "torch"}):
            raise ValueError("Invalid manifest record.")
        path = args.kit.joinpath(*relative.parts)
        if not path.resolve().is_relative_to(args.kit.resolve()):
            raise ValueError("File escapes kit directory.")
        if path in seen:
            raise ValueError("Duplicate file in manifest.")
        seen.add(path)
        if args.fetch and not path.exists():
            if urlsplit(url).scheme != "https" or urlsplit(url).hostname not in {
                    "files.pythonhosted.org", "download.pytorch.org", "download-r2.pytorch.org",
                    "huggingface.co", "github.com"}:
                raise ValueError("Unrecognized artifact source.")
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                part = Path(tmp.name)
            try:
                with urlopen(url, timeout=120) as source, part.open("wb") as dest:
                    if urlsplit(source.geturl()).scheme != "https":
                        raise ValueError("Insecure redirect.")
                    shutil.copyfileobj(source, dest)
                verify(part, digest)
                part.replace(path)
            finally:
                part.unlink(missing_ok=True)
        else:
            verify(path, digest)
    wheel_dir = args.kit / "wheels"
    if wheel_dir.is_dir() and any(path not in seen for path in wheel_dir.glob("*.whl")):
        raise ValueError("Unexpected file in wheelhouse. Use a separate empty kit per target.")
    if not seen:
        raise ValueError("Empty manifest.")
    print(f"Verified {len(seen)} files.")


if __name__ == "__main__":
    main()
