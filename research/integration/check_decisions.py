"""Compare fresh, identical digital challenges with the published Python source and archived photo controls."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
BASE = "4c5131c46617d809ab66fe245da5a3d43afb4bb7"
APP_FILES = ("app.py", "enroll.py", "verify.py", "detector_runtime.py", "face_utils.py", "trial_log.py",
             "templates/result.html", "results/development/locked.json", "results/validation/weights.json")


def digital_challenges(source, detector, gesture, pair):
    # One process and ephemeral enrollment per version/configuration. All bytes stay local.
    sys.path.insert(0, str(source))
    with TemporaryDirectory() as tmp:
        log = Path(tmp) / "scores.jsonl"
        os.environ.update(DFA_ENROLL_DIR=tmp, DFA_TRIAL_LOG=str(log), DFA_TRIAL_STATION="0",
                          DFA_DETECTOR=detector, DFA_DEVICE="cpu", DFA_CHALLENGE_MODE=gesture,
                          DFA_CROSS_FRAME_IDENTITY=pair, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        import torch
        torch.set_num_threads(4)
        from app import app
        client = app.test_client()
        images = [(ROOT/"samples"/name).read_bytes() for name in ("enroll.png", "enroll2.png", "enroll3.png")]
        def upload(data):
            return BytesIO(data), "digital.png"
        enrolled = client.post("/enroll", data=dict(name="control", photos=[upload(data) for data in images]))
        assert enrolled.status_code == 200 and "Enrolled control" in enrolled.text
        # Supply controlled poses at the measurement boundary. Both different, original
        # control photos still go through real localization, screening and identity inference.
        import verify
        modern = hasattr(verify, "authenticate")
        observer_name = "face_observation" if modern else "analyze_face"
        observer = getattr(verify, observer_name)
        for direction, end in (("left", -13), ("right", 13), ("left", 0)):
            angles = iter((0, end))
            def observed(*args, **kwargs):
                observation = list(observer(*args, **kwargs))
                observation[2] = next(angles)
                return tuple(observation)
            with ExitStack() as stack:
                stack.enter_context(patch("app.choice", return_value=direction))
                if gesture == "roll":
                    stack.enter_context(patch.object(verify, observer_name, side_effect=observed))
                issued = client.post("/liveness/start", data=dict(name="control", trial="genuine", neutral=upload(images[0])))
                assert issued.json["direction"] == direction
                # The yaw controls use unchanged frames and directly measured geometry.
                last = images[1] if gesture == "roll" else images[0]
                reply = client.post("/liveness/verify", data=dict(neutral=upload(images[0]), response=upload(last)))
                assert reply.status_code == 200
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        for r in rows:
            r.pop("id")
        return rows


def run(source, detector, gesture="roll", pair="0"):
    output = subprocess.check_output([sys.executable, "-B", str(Path(__file__).resolve()), "--worker",
                                     str(source), detector, gesture, pair], text=True)
    return json.loads(output.splitlines()[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    parser.add_argument("--runs", type=Path, default=ROOT/".runtime/checks")
    parser.add_argument("--output", type=Path, default=ROOT/"results/integration/decision-parity.json")
    args = parser.parse_args()
    if args.worker:
        source, detector, gesture, pair = args.worker
        print(json.dumps(digital_challenges(Path(source), detector, gesture, pair)))
        return
    summary = {"base": BASE, "device": "cpu", "torch_threads": 4, "physical_trials": 0, "detectors": {}}
    with TemporaryDirectory() as tmp:
        source = Path(tmp)
        # Only the reviewed source and locks are exported. No hooks, private state or old media.
        for name in APP_FILES:
            data = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{BASE}:{name}"])
            path = source/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        directory = source/".runtime/development/community"
        directory.mkdir(parents=True)
        for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
            (directory/name).symlink_to(ROOT/".runtime/development/community"/name)
        for detector in ("community", "incumbent"):
            path = f"results/milestone/functional-{detector}.json"
            expected_bytes = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{BASE}:{path}"])
            old = json.loads(expected_bytes)["records"]
            new = json.loads((args.runs/f"functional-{detector}.json").read_text())["records"]
            assert len(old) == len(new) == 10
            for prior, current in zip(old, new):
                for key in ("fixture", "route", "detector", "passed", "reason", "frames", "displayed"):
                    assert prior[key] == current[key], (detector, prior["fixture"], key)
            baseline, candidate = run(source, detector), run(ROOT, detector)
            assert len(baseline) == len(candidate) == 3
            for prior, current in zip(baseline, candidate):
                for key in ("route", "direction", "passed", "reason", "frames"):
                    assert prior[key] == current[key], (detector, prior["direction"], key)
            if detector == "community":
                assert [r["reason"] for r in candidate] == ["accepted", "accepted", "motion"]
            summary["detectors"][detector] = dict(archived_transactions=len(old),
                archived_evidence_sha256=sha256(expected_bytes).hexdigest(),
                exact_frame_score_matches=sum("score" in frame for r in old for frame in r["frames"]),
                exact_identity_score_matches=sum("cosine" in frame for r in old for frame in r["frames"]),
                different_verdicts=0, different_display_messages=0, different_frame_measurements=0,
                paired_controlled_roll_reasons=[r["reason"] for r in candidate])
        research = run(ROOT, "community", gesture="yaw", pair="1")
        assert all(r["challenge_mode"] == "yaw" and r["cross_frame_required"] for r in research)
        assert all(len(r["frames"]) == 2 and r["pair_cosine"] is not None for r in research)
        assert all(r["reason"] == "motion" for r in research)
        summary["yaw_with_pair"] = {"repeated_still_controls": len(research),
                                    "motion_rejections": len(research), "both_direct_checks_and_pair_measured": len(research)}
    args.output.write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
