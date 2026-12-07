"""Recompute detector, localization and identity outcomes from the paired rows."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from corruptions import LEVELS

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results/robustness"
MODELS={"community":"community_logit","incumbent":"incumbent_crop_score"}


def save_csv(name, rows):
    with (OUT/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quantile(x,q):
    return float(np.quantile(x,q)) if x else None


def plot(rows,gates):
    palette={"community":"#00697f","incumbent":"#ad5817"}
    lookup={(r["family"],r["severity"],r["detector"]):r for r in rows if r["view"]=="configured"}
    gate_index={(r["family"],r["severity"],r["panel"],r["detector"]):r for r in gates}
    for gate_plot in (False,True):
        fig,axes=plt.subplots(5,3,figsize=(10.8,13.3),sharex=True,sharey=True)
        for ax,family in zip(axes.flat,LEVELS):
            keys=[("clean",0)]+[(family,s) for s in (1,2,3)]
            if gate_plot:
                for panel,color in [("real","#00697f"),("fake","#ad5817")]:
                    values=[gate_index[f,s,panel,"community"] for f,s in keys]
                    ax.plot(range(4),[100*(1-v["localized"]/v["attempts"]) for v in values],
                            color=color,marker=".",label=panel)
                for mode,color in palette.items():
                    values=[gate_index[f,s,"reused_enrollment",mode] for f,s in keys]
                    ax.plot(range(4),[100*v["accepted"]/v["attempts"] for v in values],color=color,marker="x",ls="--")
            else:
                for mode,color in palette.items():
                    values=[lookup[f,s,mode] for f,s in keys]
                    for field,style in [("fnr","-"),("fpr","--")]:
                        ax.plot(range(4),[100*v[field] for v in values],color=color,ls=style,marker=".")
            ax.set_title(family.replace("_"," "),fontsize=10)
            ax.set_ylim(-3,103);ax.set_xticks(range(4))
            ax.grid(alpha=.16);ax.spines[["right","top"]].set_visible(False)
        if gate_plot:
            labels=["Real localization failure","Synthetic localization failure","Community control acceptance","Incumbent control acceptance"]
            title="Face localization and photo-login controls"
        else:
            labels=["Community FNR","Incumbent FNR","Community FPR","Incumbent FPR"]
            title="Detector errors across fixed corruption levels"
        legend=[Line2D([],[],color=c,ls=style,label=label) for c,style,label in zip(
            [palette["community"],palette["incumbent"]]*2,["-","-","--","--"],labels)]
        fig.suptitle(title,fontsize=15,y=.99)
        fig.legend(handles=legend,loc="upper center",bbox_to_anchor=(.5,.969),ncol=2,frameon=False)
        fig.supxlabel("Severity (0 = clean, 3 = substantial)")
        fig.supylabel("Percentage")
        fig.tight_layout(rect=[.025,.025,1,.91])
        fig.savefig(OUT/("gates-curves.png" if gate_plot else "detector-curves.png"),dpi=145)
        plt.close(fig)


def main():
    protocol=json.loads((OUT/"protocol.json").read_text())
    thresholds={"community":protocol["community_raw_threshold"],"incumbent":protocol["incumbent_probability_threshold"]}
    conditions=defaultdict(list)
    with (OUT/"paired.csv").open() as f:
        for r in csv.DictReader(f):
            conditions[r["family"],int(r["severity"])].append(r)
    clean={r["source_sha256"]:r for r in conditions["clean",0]}
    assert len(conditions)==protocol["conditions"] and len(clean)==2*protocol["count_per_class"]+4
    metrics=[];shifts=[];gates=[]
    for (family,severity),full in conditions.items():
        assert len(full)==len(clean) and {r["source_sha256"] for r in full}==clean.keys()
        rows=[r for r in full if r["panel"]=="comparison"]
        key=dict(family=family,severity=severity)
        for mode,field in MODELS.items():
            for view in (["configured","matched_localized"] if mode=="community" else ["configured"]):
                scored=[r for r in rows if r[field] and (view=="configured" or r["localized"]=="1")]
                y=np.array([int(r["label"]) for r in scored]);z=np.array([float(r[field]) for r in scored])
                pred=z>=thresholds[mode]
                tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
                metrics.append(dict(**key,detector=mode,view=view,n=len(y),tn=tn,fp=fp,fn=fn,tp=tp,
                                     auc=roc_auc_score(y,z),f1=f1_score(y,pred),fpr=fp/(fp+tn),fnr=fn/(fn+tp)))
            for label in ("0","1"):
                sub=[r for r in rows if r["label"]==label and r[field]]
                scores=[float(r[field]) for r in sub]
                delta=[float(r[field])-float(clean[r["source_sha256"]][field]) for r in sub if clean[r["source_sha256"]][field]]
                shifts.append(dict(**key,detector=mode,label=int(label),scored=len(scores),paired=len(delta),
                                   score_p10=quantile(scores,.1),score_median=quantile(scores,.5),score_p90=quantile(scores,.9),
                                   paired_shift_p10=quantile(delta,.1),paired_shift_median=quantile(delta,.5),paired_shift_p90=quantile(delta,.9)))
            for panel,group in [("real",[r for r in rows if r["label"]=="0"]),("fake",[r for r in rows if r["label"]=="1"]),
                                ("reused_enrollment",[r for r in full if r["panel"] in protocol["identity_controls"][:3]]),
                                ("repository_probe",[r for r in full if r["panel"]=="probe.png"])]:
                counts=Counter(r[mode+"_verdict"] for r in group)
                cos=[float(r["cosine"]) for r in group if r["cosine"]]
                delta=[float(r["cosine"])-float(clean[r["source_sha256"]]["cosine"]) for r in group
                       if r["cosine"] and clean[r["source_sha256"]]["cosine"]]
                assert sum(counts.values())==len(group)
                gates.append(dict(**key,detector=mode,panel=panel,attempts=len(group),localized=len(cos),
                                  localization_failures=counts["localization"],synthetic_screen_rejections=counts["synthetic_screen"],
                                  identity_rejections=counts["identity"],accepted=counts["accepted"],cosine_median=quantile(cos,.5),
                                  paired_cosine_shift_median=quantile(delta,.5),identity_only_matches=sum(v>=.6 for v in cos)))
    save_csv("detector-metrics.csv",metrics);save_csv("score-shifts.csv",shifts);save_csv("gate-results.csv",gates)
    plot(metrics,gates)
    print(f"Verified {len(conditions)} conditions on {len(clean)} identical sources each.")


if __name__=="__main__":main()
