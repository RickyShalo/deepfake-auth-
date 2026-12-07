"""Build a local reviewed-file overlay for the owner. Never operate on Git references."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/".runtime/milestone/owner-review"
APP=["README.md",".gitignore","app.py","outcome.py","detector_runtime.py","trial_log.py","enroll.py","face_utils.py","verify.py","requirements.txt",
     "templates/base.html","templates/index.html","templates/liveness.html","templates/result.html","templates/trial_kind.html","templates/trials.html","statics/liveness.js","statics/style.css"]
EVIDENCE=["final-verification.json","functional-community.json","functional-incumbent.json","preserved.json","integration-parity.json","verification.txt","model-citations.json"]
ROBUST=["protocol.json","paired.csv","detector-metrics.csv","score-shifts.csv","gate-results.csv","detector-curves.png","gates-curves.png"]
PUBLIC_DOCS=("ARCHITECTURE CHANGELOG DATASETS DETECTOR_DEVELOPMENT DETECTOR_RESULTS LIMITATIONS "
             "METHODOLOGY MILESTONE MODELS PHYSICAL_TRIALS RESULTS ROBUSTNESS SECURITY SUBMISSION IMPLEMENTATION_COMPARISON INTEGRATION_PLAN INTEGRATION references").split()


def main():
    files={ROOT/name for name in APP}
    files.update(ROOT/"docs"/(name+".md") for name in PUBLIC_DOCS)
    files.add(ROOT/"docs/reports/Project3.pdf")
    files.add(ROOT/"demo/experimental-milestone.mp4")
    files.add(ROOT/"demo/rejected_fake.png")
    files.update(ROOT/name for name in ("setup.py","extract_samples.py","evaluate_dataset.py","test_models.py"))
    files.update(ROOT/"results"/name for name in ("metrics.txt","predictions.csv","roc_curve.png",
                 "precision_recall_curve.png","confusion_matrix.png","generated_faces.csv","liveness_controls.csv"))
    files.update(ROOT/"research/comparison"/name for name in ("compare.py","runtime.py","heldout.py",
                 "check_results.py","plot_corruptions.py"))
    files.update(ROOT/"results/comparison"/name for name in ("development-pairs.csv","metrics.json",
                 "photo-gates.csv","runtime-prototype.json","runtime-main.json","external-pairs.csv",
                 "official-pairs.csv","heldout-metrics.json","paired-corruptions.png"))
    files.update(ROOT/"research/integration"/name for name in ("test_transactions.py", "check_decisions.py"))
    files.update(ROOT/"results/integration"/name for name in ("decision-parity.json", "processor-parity.json"))
    files.add(ROOT/"research/milestone/incumbent-source.zip")
    root_scripts = ("acquire_dataset.py", "evaluate.py", "prepare_manifest.py", "reproduce_original.py", "summarize.py")
    files.update(ROOT/"research"/name for name in root_scripts)
    registered = json.loads((ROOT/"results/development/experiment-files.json").read_text())
    for name, expected in registered.items():
        if name.startswith("research/development/") and Path(name).suffix in {".py", ".sh"}:
            path = ROOT/name
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Registered development source changed: {name}")
            files.add(path)
    milestone_scripts = ("acquire_community.py check_capture.js check_integration.py check_station.py corruption_study.py "
                         "corruptions.py functional.py make_demo.py owner_packet.py physical_summary.py summarize_corruptions.py "
                         "verify_citations.py verify_milestone.py").split()
    files.update(ROOT/"research/milestone"/name for name in milestone_scripts)
    preserved=json.loads((ROOT/"results/milestone/preserved.json").read_text())
    for name, expected in preserved.items():
        if name.startswith(("results/development/", "results/validation/")):
            path=ROOT/name
            if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                raise ValueError(f"Historical evidence changed: {name}")
            files.add(path)
    files.update(ROOT/"results/milestone"/name for name in EVIDENCE)
    files.update(ROOT/"results/robustness"/name for name in ROBUST)
    OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
    manifest={}
    bundle=OUT/"deepfake-auth-overlay.zip"
    temp=bundle.with_suffix(".part")
    with ZipFile(temp,"w",ZIP_DEFLATED) as z:
        for p in sorted(files):
            name=str(p.relative_to(ROOT))
            if p.resolve()!=p or any(part.startswith(".") for part in p.relative_to(ROOT).parts if part!=".gitignore"):
                raise ValueError(f"Unexpected path: {name}")
            data=p.read_bytes()
            if p.suffix in {".py",".md",".json",".csv",".txt",".js",".html",".sh"}:
                if any(token in data for token in (str(Path.home()).encode()+b"/",
                              b"-----BEGIN "+b"OPENSSH PRIVATE KEY-----")):
                    raise ValueError(f"Private identifier found in {name}")
            z.writestr(name,data)
            manifest[name]=hashlib.sha256(data).hexdigest()
    with ZipFile(temp) as z:
        assert z.testzip() is None and set(z.namelist())==set(manifest)
        assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in manifest.items())
    temp.replace(bundle)
    (OUT/"files.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"Verified owner-review overlay: {len(manifest)} files.")


if __name__=="__main__":
    main()
