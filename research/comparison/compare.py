"""Compare the two frozen screens on the preserved, paired development and corruption scores."""
import csv
import json
import math
from pathlib import Path

from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/comparison"
DEV = ROOT / "results/development"
COMMUNITY = json.loads((DEV / "locked.json").read_text())["config"]["calibration"]["threshold_01"]
MAIN = 0.7


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def metrics(labels, scores, cutoff):
    decisions = [score >= cutoff for score in scores]
    tn, fp, fn, tp = map(int, confusion_matrix(labels, decisions, labels=[0, 1]).ravel())
    return dict(n=len(labels), tn=tn, fp=fp, fn=fn, tp=tp,
                accuracy=(tp+tn)/len(labels), precision=tp/(tp+fp) if tp+fp else 0.0,
                recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn), auc=roc_auc_score(labels, scores),
                fpr=fp/(fp+tn), fnr=fn/(tp+fn))


def summarize(rows):
    result = {}
    for mode, threshold in (("prototype", COMMUNITY), ("main", MAIN)):
        scored = [r for r in rows if r[mode] is not None]
        common = [r for r in scored if r["main"] is not None and r["prototype"] is not None]
        for subset, records in (("scored", scored), ("matched", common)):
            m = metrics([r["label"] for r in records], [r[mode] for r in records], threshold)
            result[f"{mode}_{subset}"] = dict(m, attempted=len(rows), excluded=len(rows)-len(records))
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    def candidate(name):
        return {r["path"]: r for r in read(DEV/"candidates"/f"{name}-pretrained.csv") if r["role"] == "comparison"}
    proto = candidate("community-whole")
    other = candidate("baseline-tight")
    assert proto.keys() == other.keys()
    paired = []
    for path, a in proto.items():
        b = other[path]
        assert a["label"] == b["label"]
        logit = b["raw_logit"]
        paired.append(dict(path=path, label=int(a["label"]), prototype=float(a["raw_logit"]),
                           main=1/(1+math.exp(-float(logit))) if logit else None))
    write_csv(OUT/"development-pairs.csv", paired)
    result = {"development": summarize(paired), "corruptions": {}}
    trials = read(ROOT/"results/robustness/paired.csv")
    gates = []
    for family, severity in sorted({(r["family"], int(r["severity"])) for r in trials}):
        subset = [r for r in trials if r["family"] == family and int(r["severity"]) == severity]
        samples = []
        for r in subset:
            p = float(r["community_logit"])
            b = float(r["incumbent_crop_score"]) if r["incumbent_crop_score"] else None
            if r["panel"] == "comparison":
                samples.append(dict(label=int(r["label"]), prototype=p, main=b))
            for mode, score, threshold in (("prototype", p, COMMUNITY), ("main", b, MAIN)):
                if not int(r["localized"]):
                    verdict = "localization"
                elif score >= threshold:
                    verdict = "synthetic_screen"
                else:
                    verdict = "accepted" if float(r["cosine"]) >= 0.6 else "identity"
                if mode == "prototype":
                    assert verdict == r["community_verdict"]
                gates.append(dict(source=r["source_sha256"], panel=r["panel"], label=r["label"], family=family,
                                  severity=severity, implementation=mode, verdict=verdict))
        result["corruptions"][f"{family}/{severity}"] = summarize(samples)
    assert len(result["corruptions"]) == 46 and len(gates) == 2*6072
    write_csv(OUT/"photo-gates.csv",gates)
    (OUT/"metrics.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
