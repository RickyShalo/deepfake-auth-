"""Consent, transaction grouping and dashboard regression checks using temporary test data."""
from io import BytesIO
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def main():
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)/"private.jsonl"
        os.environ.update(DFA_TRIAL_STATION="1", DFA_ENROLL_DIR=tmp, DFA_TRIAL_LOG=str(dest),
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        from app import app
        from outcome import Outcome
        from trial_log import record
        client=app.test_client()
        consent=dict(name="fixture",trial="genuine",opt_in="yes",source_unit="2")
        image=BytesIO()
        Image.new("RGB",(32,32)).save(image,"PNG")
        def file():
            return BytesIO(image.getvalue()),"input.png"
        class Links(HTMLParser):
            def __init__(self):
                super().__init__()
                self.targets = []
            def handle_starttag(self, tag, attrs):
                if tag == "a":
                    self.targets.append(dict(attrs)["href"])
        dashboard = client.get("/trials")
        assert dashboard.status_code==200
        links = Links()
        links.feed(dashboard.get_data(as_text=True))
        assert len(links.targets)==8
        for target in links.targets:
            page=client.get(target)
            assert page.status_code==200 and 'name="source_unit"' in page.get_data(as_text=True),target
        assert client.post("/verify",data=dict(name="fixture",trial="genuine",photo=file())).status_code==400
        assert not dest.exists()
        response=client.post("/verify",data=dict(**consent,photo=file()))
        assert response.status_code==200
        row=json.loads(dest.read_text().splitlines()[0])
        assert row["reason"]=="unknown_enrollment" and row["liveness"]=="not_applicable" and row["source_unit"]==2
        assert "fixture" not in dest.read_text()
        observation = Outcome("motion", ["Challenge failed: fixture motion control."],
                              [{"score":-1.0,"cosine":.8,"tilt_degrees":0.0,"reason":"accepted"}]*2)
        with patch("app.authenticate",return_value=observation):
            for _ in range(2):
                assert client.post("/liveness/start",data=dict(**consent,neutral=file())).status_code==200
                response=client.post("/liveness/verify",data=dict(neutral=file(),response=file(),source_unit="3",trial="print"))
                assert response.status_code==200
        rows=[json.loads(item) for item in dest.read_text().splitlines()]
        assert len({r["id"] for r in rows})==3
        assert all((r["kind"],r["source_unit"],r["liveness"],r["reason"])==("genuine",2,"failed","motion") for r in rows[1:])
        assert "2 recorded / 2 requested" in client.get("/trials").get_data(as_text=True)
        original = dest.read_bytes()
        dest.with_name("annotations.json").write_text(json.dumps({
            rows[-1]["id"]: {"observed_kind":"phone_photo", "note":"Fixture medium correction."}
        }))
        assert "1 recorded / 2 requested" in client.get("/trials").get_data(as_text=True)
        subprocess.run([sys.executable, str(Path(__file__).with_name("physical_summary.py")), "--log", str(dest)],
                       check=True, capture_output=True)
        summary = json.loads(dest.with_name("summary.json").read_text())
        assert summary["corrected_records"] == 1
        assert sum(condition["completed"] for condition in summary["conditions"]) == 1
        assert "Fixture medium correction." in dest.with_name("summary.md").read_text()
        assert dest.read_bytes() == original
        assert record("", "photo","community",Outcome("invalid_input", [])) is None
        print("Consent, guided routes, repeat counts, motion status and preservation of corrected records verified.")


if __name__=="__main__":main()
