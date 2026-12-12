"""Fetch the registered original rotation JPEGs from VidTIMIT, one source ZIP at a time."""
from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import requests

from research.perceptual.cohort import partition
from research.perceptual.prepare_vidtimit import RangeZip, get

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / ".runtime/perceptual/vidtimit"
ARCHIVES = ROOT / ".runtime/view_memory/archives"
RECORD_SHA = "920bdea0bffd10bdd28ad61efe8ccab399af905b84553eb72bf98468eb7d2d7b"


def hash_file(path, algorithm):
    with path.open("rb") as stream:
        return file_digest(stream, algorithm).hexdigest()


def verify(path, entry):
    if path.stat().st_size != entry["size"] or "md5:" + hash_file(path, "md5") != entry["checksum"]:
        raise ValueError("file differs from the publisher's size or checksum")


def snapshot(entry):
    return ARCHIVES / (entry["key"] + ".rotation")


def ready(entry):
    return (ARCHIVES / entry["key"]).is_file() or snapshot(entry).is_dir()


class RotationMembers:
    """Expose original frame ordinals, with bytes only for registered candidate frames."""
    def __init__(self, archive, names):
        self.archive = archive
        self.names = names

    def namelist(self):
        return self.names

    def read(self, member):
        return self.archive.read(member)


@contextmanager
def open_archive(entry):
    full = ARCHIVES / entry["key"]
    if full.is_file():
        verify(full, entry)
        with ZipFile(full) as archive:
            yield archive
        return
    folder = snapshot(entry)
    receipt = json.loads((folder / "receipt.json").read_bytes())
    if (receipt["publisher_md5"] != entry["checksum"] or receipt["size"] != entry["size"]
            or receipt["members_sha256"] != hash_file(folder / "members.json", "sha256")
            or receipt["candidates_sha256"] != hash_file(folder / "candidates.zip", "sha256")):
        raise ValueError("rotation snapshot differs from its source receipt")
    with ZipFile(folder / "candidates.zip") as archive:
        yield RotationMembers(archive, json.loads((folder / "members.json").read_bytes()))


def fetch_rotations(client, entry):
    # Fetch the original ZIP index and contiguous regions covering the sampled frames.
    # ZipFile then checks each decoded member against the CRC in that original index.
    view = RangeZip(client, entry)
    person = Path(entry["key"]).stem
    names = []
    with TemporaryDirectory(dir=ARCHIVES) as temp:
        work = Path(temp) / "rotation"
        work.mkdir(mode=0o700)
        with ZipFile(view) as remote, ZipFile(work / "candidates.zip", "x") as local:
            infos = sorted(remote.infolist(), key=lambda i: i.header_offset)
            ends = {m.filename: following for m, following in zip(infos, [i.header_offset for i in infos[1:]] + [remote.start_dir])}
            for clip in ("head", "head2", "head3"):
                prefix = f"{person}/video/{clip}/"
                frames = sorted((i for i in infos if i.filename.startswith(prefix) and i.filename[len(prefix):].isdigit()),
                                key=lambda i: int(i.filename[len(prefix):]))
                names.extend(i.filename for i in frames)
                chosen = frames[:math.ceil(.65 * len(frames)):2]
                if not chosen:
                    continue
                start = min(i.header_offset for i in chosen)
                stop = max(ends[i.filename] for i in chosen)
                response = get(client, view.url, headers={"Range": f"bytes={start}-{stop-1}", "Accept-Encoding": "identity"})
                if (response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{view.size}"
                        or len(response.content) != stop - start):
                    raise ValueError("received an incorrect rotation archive range")
                view.blocks = [(start, response.content)]
                for info in chosen:
                    local.writestr(info.filename, remote.read(info))
        (work / "members.json").write_text(json.dumps(names))
        receipt = dict(publisher_md5=entry["checksum"], size=entry["size"], members_sha256=hash_file(work / "members.json", "sha256"),
                       candidates_sha256=hash_file(work / "candidates.zip", "sha256"))
        (work / "receipt.json").write_text(json.dumps(receipt, indent=2))
        work.rename(snapshot(entry))


def main():
    os.umask(0o077)
    metadata = (SOURCE / "zenodo-record.json").read_bytes()
    if sha256(metadata).hexdigest() != RECORD_SHA:
        raise ValueError("expected archived Zenodo 158963 release index")
    entries = json.loads(metadata)["files"]
    verify(SOURCE / "vidtimit_documentation.pdf", next(e for e in entries if e["key"].endswith(".pdf")))
    zips = {Path(e["key"]).stem: e for e in entries if e["key"].endswith(".zip")}
    groups = partition(zips)
    ARCHIVES.mkdir(parents=True, exist_ok=True, mode=0o700)
    with requests.Session() as client:
        for group in ("development", "evaluation"):
            for index, person in enumerate(sorted(groups[group]), 1):
                entry = zips[person]
                if ready(entry):
                    with open_archive(entry):
                        pass
                else:
                    fetch_rotations(client, entry)
                print(f"{group}: verified {index}/{len(groups[group])} rotation sets", flush=True)


if __name__ == "__main__":
    main()
