"""Check preserved evidence and independently reconstruct both gate decisions."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results/robustness"


def main():
    preserved=json.loads((ROOT/"results/milestone/preserved.json").read_text())
    with ZipFile(ROOT/".runtime/milestone/preintegration.zip") as z:
        assert set(z.namelist())==set(preserved)
        for name,expected in preserved.items():
            assert hashlib.sha256(z.read(name)).hexdigest()==expected
            if name.startswith(("results/development/","results/validation/")):
                assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected
    with ZipFile(ROOT/"research/milestone/incumbent-source.zip") as z:
        assert all(hashlib.sha256(z.read(name)).hexdigest()==preserved[name] for name in z.namelist())
    by_condition=defaultdict(list)
    with (OUT/"paired.csv").open() as f:
        for r in csv.DictReader(f):
            by_condition[r["family"],r["severity"]].append(r)
    with (ROOT/"results/development/inventory.csv").open() as f:
        dev={r["sha256"]:r["label"] for r in csv.DictReader(f) if r["role"]=="comparison"}
    config=json.loads((OUT/"protocol.json").read_text())
    fields={"incumbent":("incumbent_crop_score",.5),"community":("community_logit",5.499437332153321)}
    matrices=defaultdict(Counter)
    distinct={r["source_sha256"] for r in by_condition["clean","0"]}
    for condition,rows in by_condition.items():
        assert len(rows)==len(distinct) and {r["source_sha256"] for r in rows}==distinct
        for r in rows:
            if r["panel"]=="comparison":
                assert dev[r["source_sha256"]]==r["label"]
            for model,(field,threshold) in fields.items():
                observed=bool(int(r["localized"]))
                assert bool(r["cosine"])==observed and bool(r["incumbent_crop_score"])==observed
                classify=bool(r[field]) and float(r[field])>=threshold
                expected="localization"
                if observed:
                    expected="synthetic_screen" if classify else "accepted" if float(r["cosine"])>=.6 else "identity"
                assert expected==r[model+"_verdict"]
                if r["panel"]=="comparison" and r[field]:
                    matrices[*condition,model][int(r["label"]),int(classify)]+=1
    with (OUT/"detector-metrics.csv").open() as f:
        for m in csv.DictReader(f):
            if m["view"]!="configured":continue
            key=(m["family"],m["severity"],m["detector"])
            counts=matrices[key]
            assert [counts[i,j] for i,j in ((0,0),(0,1),(1,0),(1,1))]==[int(m[x]) for x in ("tn","fp","fn","tp")]
            field=fields[m["detector"]][0]
            scored=[r for r in by_condition[key[:2]] if r["panel"]=="comparison" and r[field]]
            auc=roc_auc_score([int(r["label"]) for r in scored],[float(r[field]) for r in scored])
            assert abs(auc-float(m["auc"]))<1e-12
    assert len(by_condition)==config["conditions"] and len(distinct)==config["count_per_class"]*2+4
    print(f"Verified {len(preserved)} preserved files, the historical source archive, {len(by_condition)} conditions, "
          f"{sum(map(len,by_condition.values())):,} paired observations, both gate decisions, confusion matrices and ROC-AUC.")


if __name__=="__main__":main()
