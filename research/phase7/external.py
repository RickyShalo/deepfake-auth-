"""Offline intake for the two-part 4K release. No automatic access or subject selection."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import json
import os
import shutil

import cv2
import numpy as np

PINS=("ab07ab1b029d1657f3458d64284abba96973dda72e16d1ed4601b5c65c69ecaf",
      "2bd591baf023a16d35854710764d38b4fcaed7e58c93270db52c8397380384b6")
LIGHTS=("medium","warm","cold","low","bright")


def schedule(plan):
    if plan.get("authorized") is not True or plan.get("reviewed_identities") is not True:
        raise ValueError("authorization and identity reconciliation required")
    roster=plan["roster"]
    if len(roster)!=11 or len({p["code"] for p in roster})!=11:
        raise ValueError("11 distinct source identities required")
    jobs=[]
    seen=set()
    for i,record in enumerate(roster):
        if set(record["visits"])!=set(LIGHTS):
            raise ValueError("keep all scheduled cells including absent ones")
        for j,key in enumerate(LIGHTS):
            file=record["visits"][key]
            if file is not None:
                part,path=file
                if part not in (1,2) or (part,path) in seen or not path.lower().endswith(".mp4"):
                    raise ValueError("unsupported or reused clip")
                seen.add((part,path))
            jobs.append((i,j,file))
    return jobs


def sample(capture):
    """Preserve the order of 18 bins. No best pose, success or face filtering."""
    n=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if n<18:
        return [None]*18
    selected={int(n*(k+.5)/18):k for k in range(18)}
    rows=[None]*18
    for t in range(n):
        if not capture.grab():
            break
        if t in selected:
            ok,image=capture.retrieve()
            if ok:
                if image.shape[:2]!=(3840,2160):
                    raise ValueError("verify orientation and native raster before use")
                rows[selected[t]]=image
    return rows


def pinned(path,digest):
    h=sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
    if h.hexdigest()!=digest:
        raise ValueError("checksum mismatch")


def observations(root):
    """Optional input. Requires a future frozen manifest, not present in this study."""
    folder=root.parent/"phase7_ndsu"
    path=folder/"plan.json"
    pinned(path,os.environ["PHASE7_AUTHORIZED_PLAN_SHA256"])
    jobs=schedule(json.loads(path.read_bytes()))
    for i,digest in enumerate(PINS):
        pinned(folder/f"part{i+1}.zip",digest)
    seen=set()
    with TemporaryDirectory(dir=folder) as temp:
        dest=Path(temp)/"one.mp4"
        for i,j,file in jobs:
            views=[None]*18
            if file is not None:
                part,member=file
                with ZipFile(folder/f"part{part}.zip") as z:
                    info=z.getinfo(member)
                    if (info.CRC,info.file_size) in seen or info.file_size>2**30:
                        raise ValueError("review related or unexpectedly large clip")
                    seen.add((info.CRC,info.file_size))
                    with z.open(member) as source,dest.open("wb") as out:
                        shutil.copyfileobj(source,out)
                video=cv2.VideoCapture(str(dest))
                try:
                    views=sample(video)
                finally:
                    video.release()
            for k,image in enumerate(views):
                yield (i,j,k),image
