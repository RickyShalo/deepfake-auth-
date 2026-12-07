"""Run only in the project's isolated Linux guest. Download three pinned data files."""
import hashlib
import os
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

SOURCE="https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT/resolve/ac6ee457bea904a373065754107451793b56db00"
DIGESTS={
    "config.json":"4b425d089842fecf8f25fc52aa44d09f49607ef89a0e2ff685ced6ec1c70e9b1",
    "preprocessor_config.json":"d5e70eaba99880a52978157cf4e6ee71502fed9479dd7b659854107e131ee8f6",
    "model.safetensors":"275ba982236ddd6afddf7131f8133e89f537574b964cf8fa5825b4956d741692",
}


def main():
    mounts=Path("/proc/mounts").read_text().splitlines()
    if any(m.split()[2] in {"9p","virtiofs","fuse.sshfs"} for m in mounts) or os.environ.get("SSH_AUTH_SOCK"):
        raise RuntimeError("Expected an isolated guest with no host mounts or forwarded agent.")
    if any(v for k,v in os.environ.items() if k.lower() in {"http_proxy","https_proxy","all_proxy"}):
        raise RuntimeError("Expected direct guest requests.")
    out=Path("/tmp/dfa-community")
    out.mkdir(exist_ok=True,mode=0o700)
    for filename,expected in DIGESTS.items():
        tmp=out/(filename+".part")
        with urlopen(SOURCE+"/"+filename,timeout=120) as source,tmp.open("wb") as dest:
            copyfileobj(source,dest)
        with tmp.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
                raise ValueError(f"Digest mismatch: {filename}")
        tmp.replace(out/filename)
        print(filename,expected)


if __name__=="__main__":main()
