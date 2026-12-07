"""Offline CPU comparison of the pinned collaborators' checkout and local prototype."""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
REMOTE = "903da334a1799de0812e2bb3bc7fd757cbfaf8aa"
REVISION = "3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093"
OUT = ROOT/"results/comparison"


def study(version, source, work):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", DFA_DEVICE="cpu",
                      DFA_DETECTOR="community", DFA_TRIAL_STATION="0", DFA_ENROLL_DIR=str(work/"enrollments"))
    os.chdir(work)
    sys.path.insert(0, str(source))
    import torch
    torch.set_num_threads(4)
    from app import app
    import face_utils as face
    if version == "main":
        assert face.FAKE_THRESHOLD == 0.7 and face.detector.model.config._commit_hash == REVISION
        assert face.detector.model.config.id2label == {0:"Realism", 1:"Deepfake"}
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download("prithivMLmods/Deep-Fake-Detector-v2-Model", revision=REVISION, local_files_only=True))
        hashes = json.loads((ROOT/"results/validation/weights.json").read_text())
        for name in ("config.json","preprocessor_config.json","model.safetensors"):
            with (folder/name).open("rb") as handle:
                assert hashlib.file_digest(handle, "sha256").hexdigest() == hashes[name]
        def score(image):
            _, crop, _ = face.analyze(image)
            return face.get_fake_score(crop)
    else:
        from detector_runtime import screen_image
        def score(image):
            _, crop, _ = face.analyze_face(image)
            return screen_image(image,crop).score
    client = app.test_client()
    controls = {}
    def upload(data):
        return io.BytesIO(data), "fixture.png"
    def capture(label, reply):
        from html.parser import HTMLParser
        class Notes(HTMLParser):
            def __init__(self):
                super().__init__()
                self.inside = False
                self.lines = []
            def handle_starttag(self, tag, attrs):
                self.inside = tag == "li"
            def handle_endtag(self, tag):
                self.inside = False
            def handle_data(self, text):
                if self.inside:
                    self.lines.append(text)
        notes = Notes()
        notes.feed(reply.get_data(as_text=True))
        assert reply.status_code == 200 and notes.lines
        controls[label] = dict(accepted="class=\"card success\"" in reply.get_data(as_text=True), messages=notes.lines)
    enroll = [(ROOT/"samples"/name).read_bytes() for name in ("enroll.png","enroll2.png","enroll3.png")]
    capture("enroll",client.post("/enroll",data=dict(name="study",photos=[upload(b) for b in enroll])))
    assert (work/"enrollments/study.pt").is_file()
    probes = {"reused":enroll[0], "separate_probe":(ROOT/"samples/probe.png").read_bytes(),
              "generated_portrait":(ROOT/"demo/rejected_fake.png").read_bytes()}
    inputs = []
    with (ROOT/"results/development/inventory.csv").open() as handle:
        inventory = [r for r in csv.DictReader(handle) if r["role"] == "comparison"]
    with ZipFile(ROOT/".runtime/development/official.zip") as archive:
        ordered = [sorted((r for r in inventory if r["label"] == s),key=lambda r:r["sha256"]) for s in ("0","1")]
        for row in ordered[1][:3]:
            probes["fake_"+row["sha256"][:12]] = archive.read(row["path"])
        for pair in zip(ordered[0][:36],ordered[1][:36]):
            for row in pair:
                data = archive.read(row["path"])
                assert hashlib.sha256(data).hexdigest()==row["sha256"]
                inputs.append((row,data))
    for name, data in probes.items():
        capture(name,client.post("/verify",data=dict(name="study",photo=upload(data))))
    if version == "main":
        token = client.post("/challenge",data={"name":"study"}).json["token"]
        frame = "data:image/png;base64,"+base64.b64encode(enroll[0]).decode()
        response = client.post("/verify_live",data=dict(name="study",token=token,straight=frame,turned=frame))
    else:
        r = client.post("/liveness/start",data=dict(name="study",neutral=upload(enroll[0])))
        assert r.status_code == 200
        response = client.post("/liveness/verify",data=dict(neutral=upload(enroll[0]),response=upload(enroll[0])))
    capture("unchanged_two_frame_control",response)
    times = []
    scored = []
    for i,(row,data) in enumerate(inputs):
        start = time.perf_counter()
        try:
            value = score(Image.open(io.BytesIO(data)).convert("RGB"))
        except ValueError as exc:
            if str(exc) != "expected exactly one face in the photo":
                raise
            value = None
        ms = (time.perf_counter()-start)*1000
        scored.append(dict(sha256=row["sha256"],path=row["path"],label=int(row["label"]),score=value,ms=ms,warmup=i<8))
        if i >= 8:
            times.append(ms)
    assert platform.system()=="Darwin"
    result = dict(version=version,remote_commit=REMOTE,torch=torch.__version__,cpu_threads=4,device="cpu",
                  platform=platform.machine(),warmup=8,measured=len(times),median_ms=float(np.median(times)),
                  p95_ms=float(np.percentile(times,95)),peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                  controls=controls,inputs=scored)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/f"runtime-{version}.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version",choices=["prototype","main"])
    parser.add_argument("--main-checkout",type=Path,default=ROOT/".runtime/comparison/remote-main")
    args = parser.parse_args()
    source = ROOT if args.version == "prototype" else args.main_checkout.resolve()
    if args.version == "main":
        assert subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip() == REMOTE
        subprocess.run(["git","-C",str(source),"diff","--quiet","HEAD","--"],check=True)
    with tempfile.TemporaryDirectory() as temp:
        study(args.version,source,Path(temp))
