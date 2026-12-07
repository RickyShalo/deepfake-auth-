"""Check published comparisons against source scores and fixed-threshold decisions."""
import json

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from compare import COMMUNITY, DEV, MAIN, OUT, ROOT, read


def check_table(rows, table):
    for name, cutoff in (("main", MAIN), ("prototype", COMMUNITY)):
        for label in ("scored", "matched"):
            sub = [r for r in rows if r[name] != "" and (label=="scored" or r["main"]!="" and r["prototype"]!="")]
            y = np.array([int(r["label"]) for r in sub])
            scores = np.array([float(r[name]) for r in sub])
            pred = scores>=cutoff
            tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
            obs = table[name+"_"+label]
            assert (obs["tn"],obs["fp"],obs["fn"],obs["tp"])==(tn,fp,fn,tp)
            assert (obs["attempted"],obs["excluded"],obs["n"]) == (len(rows),len(rows)-len(sub),len(sub))
            calc=[accuracy_score(y,pred),precision_score(y,pred,zero_division=0),recall_score(y,pred),
                  f1_score(y,pred),roc_auc_score(y,scores),fp/(tn+fp),fn/(tp+fn)]
            assert np.allclose(calc,[obs[k] for k in ("accuracy","precision","recall","f1","auc","fpr","fnr")],atol=1e-12,rtol=0)


def main():
    metrics=json.loads((OUT/"metrics.json").read_text())
    dev=read(OUT/"development-pairs.csv")
    check_table(dev,metrics["development"])
    by_path={r["path"]:r for r in dev}
    controls=[]
    for name,cutoff in (("prototype",COMMUNITY),("main",MAIN)):
        measured=json.loads((OUT/f"runtime-{name}.json").read_text())
        times=[r["ms"] for r in measured["inputs"] if not r["warmup"]]
        assert len(times)==64 and np.allclose([np.median(times),np.percentile(times,95)],[measured["median_ms"],measured["p95_ms"]])
        assert measured["peak_process_rss_mib"]>0
        for r in measured["inputs"]:
            saved=by_path[r["path"]]
            assert (r["score"] is not None)==bool(saved["main"])
            if saved["main"]:
                assert (r["score"]>=cutoff)==(float(saved[name])>=cutoff)
        controls.append([r["sha256"] for r in measured["inputs"]])
    assert controls[0]==controls[1]
    paired=read(ROOT/"results/robustness/paired.csv")
    for condition,table in metrics["corruptions"].items():
        family,severity=condition.split("/")
        rows=[dict(label=r["label"],prototype=r["community_logit"],main=r["incumbent_crop_score"]) for r in paired
              if r["family"]==family and r["severity"]==severity and r["panel"]=="comparison"]
        assert len(rows)==128
        check_table(rows,table)
    held=json.loads((OUT/"heldout-metrics.json").read_text())
    official=read(OUT/"official-pairs.csv")
    prior=read(ROOT/"results/validation/predictions.csv")
    assert len(official)==len(prior)==20000
    for a,b in zip(official,prior):
        assert a["sha256"]==b["sha256"] and a["path"]==b["image"] and a["label"]==b["actual"]
        assert a["main"]==b["crop_score"] and (a["original_1000"]=="True")==bool(b["legacy_image"])
    check_table(official,held["official"])
    check_table([r for r in official if r["original_1000"]=="True"],held["historical_1000"])
    ext=read(OUT/"external-pairs.csv")
    retained={r["path"]:r for r in read(DEV/"external-inventory.csv") if r["eligible"]=="True"}
    old={r["path"]:r for r in read(DEV/"external-community-whole-pretrained.csv")}
    assert {r["path"] for r in ext}==retained.keys()==old.keys() and len(ext)==1974
    for r in ext:
        assert r["sha256"]==retained[r["path"]]["sha256"] and r["label"]==retained[r["path"]]["label"]
        assert (float(r["prototype"])>=COMMUNITY)==(float(old[r["path"]]["logit"])>=COMMUNITY)
    check_table(ext,held["external"])
    print("Verified 20,000 official, 1,000 nested, 1,974 external and 9,451 development rows, 46 corruption conditions and runtime decisions.")


if __name__=="__main__":
    main()
