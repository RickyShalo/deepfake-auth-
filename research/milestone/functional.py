"""Exercise normal Flask routes on reproducible, explicitly digital controls."""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"


class Messages(HTMLParser):
    def __init__(self):
        super().__init__()
        self.inside = False
        self.messages = []

    def handle_starttag(self, tag, attrs):
        self.inside = tag == "li"

    def handle_endtag(self, tag):
        self.inside = False

    def handle_data(self, data):
        if self.inside:
            self.messages.append(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the new run here instead of the historical results path")
    output = parser.parse_args().output
    with tempfile.TemporaryDirectory() as work:
        os.environ["DFA_ENROLL_DIR"] = work
        log = Path(work)/"log.jsonl"
        os.environ["DFA_TRIAL_LOG"] = str(log)
        import torch
        torch.set_num_threads(4)
        from app import app
        from detector_runtime import selected_detector
        from verify import tilt_matches
        client = app.test_client()
        detector = selected_detector()
        accepted = [Path("samples")/n for n in ("enroll.png","enroll2.png","enroll3.png")]
        def upload(data):
            return (io.BytesIO(data), "frame.png")
        records = []
        def collect(fixture, reply):
            assert reply.status_code == 200
            parsed = Messages()
            parsed.feed(reply.get_data(as_text=True))
            row = json.loads(log.read_text().splitlines()[-1])
            for frame in row["frames"]:
                if "score" in frame:
                    precision = 6 if detector == "community" else (2 if row["route"] == "enroll" else 4)
                    assert any(f"{frame['score']:.{precision}f}" in m for m in parsed.messages)
                if "cosine" in frame:
                    assert any(f"{frame['cosine']:.4f}" in m for m in parsed.messages)
            row.pop("id")
            row.pop("kind")  # Local labels here drive a temporary logging test, not physical evidence.
            row.update(fixture=fixture, displayed=parsed.messages)
            records.append(row)
            return row
        reply = client.post("/enroll",data=dict(name="study",trial="genuine",photos=[upload(p.read_bytes()) for p in accepted]))
        assert collect("three repository enrollment photos",reply)["passed"]
        def photo(fixture,data):
            return collect(fixture, client.post("/verify",data=dict(name="study",trial="genuine",photo=upload(data))))
        first = accepted[0].read_bytes()
        assert photo("reused enrollment control",first)["passed"]
        photo("repository probe; person claim unverified",(ROOT/"samples/probe.png").read_bytes())
        photo("historical generated demo portrait",(ROOT/"demo/rejected_fake.png").read_bytes())
        with (ROOT/"results/development/inventory.csv").open() as f:
            candidates=sorted((r for r in csv.DictReader(f) if r["role"]=="comparison" and r["label"]=="1"),key=lambda r:r["sha256"])[:3]
        with ZipFile(ROOT/".runtime/development/official.zip") as z:
            for i,r in enumerate(candidates,1):
                data=z.read(r["path"])
                assert hashlib.sha256(data).hexdigest()==r["sha256"]
                sample=ROOT/f".runtime/milestone/demo/stylegan-{i}.jpg"
                sample.parent.mkdir(exist_ok=True,parents=True)
                sample.write_bytes(data)
                row=photo(f"StyleGAN fixed sample {i}",data)
                row["source_sha256"]=r["sha256"]
        def start():
            reply=client.post("/liveness/start",data=dict(name="study",trial="genuine",neutral=upload(first)))
            assert reply.status_code==200
            return reply.json["direction"]
        def finish(neutral):
            return client.post("/liveness/verify",data=dict(neutral=upload(neutral),response=upload(first)))
        start()
        assert collect("identical digital frames",finish(first))["reason"]=="motion"
        repeated=finish(first)
        assert "Challenge expired" in repeated.get_data(as_text=True)
        start()
        assert collect("changed starting frame",finish(accepted[1].read_bytes()))["reason"]=="invalid_challenge"
        start()
        with patch("app.monotonic",return_value=float("inf")):
            assert collect("expired challenge",finish(first))["reason"]=="invalid_challenge"
        assert tilt_matches(0,-13,"left") and tilt_matches(0,13,"right") and not tilt_matches(0,0,"left")
        assert client.get("/").status_code==client.get("/liveness").status_code==200
        out=output or ROOT/f"results/milestone/functional-{detector}.json"
        out.write_text(json.dumps(dict(mode=detector,records=records,single_use_verified=True,
             direction_rule_unit_checks=True,live_participants=0),indent=2)+"\n")
        for row in records:
            print(row["fixture"],row["passed"],row["reason"])
        print(out.name)


if __name__=="__main__":
    main()
