"""Lock thresholds on calibration people and compare all ordered claims."""
import json
import os
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from .learn import Reader, SEEDS, MODES, predict
from .panels import load,features,baselines,legacy

PRIMARY=("uniform","norm","learned_set","recurrent")


def readers(root):
    out={}
    for mode in MODES:
        out[mode]=[]
        for seed in SEEDS:
            net=Reader(mode)
            net.load_state_dict(torch.load(root/f"{mode}-{seed}.pt",weights_only=True,map_location="cpu"))
            out[mode].append(net.eval())
    return out


def run(panel,nets,period=4,ablate=True):
    refs,owner,_,rows=panel
    times={}
    start=perf_counter()
    scores=baselines(panel)
    times["all_conventional"]=perf_counter()-start
    for mode in (("loop","open","no_prediction","no_update","no_attention") if ablate else ("loop","open")):
        start=perf_counter()
        x,_=features(panel,mode,period)
        durations=perf_counter()-start
        for model in (MODES if mode=="open" else ("loop",)):
            start=perf_counter()
            k=mode if model=="loop" else model
            p=predict(nets[model],x).reshape(len(SEEDS),len(owner),len(refs))
            scores[k]=p.mean(0)
            times[k]=durations+perf_counter()-start
            if k in MODES:
                for seed,v in zip(SEEDS,p):
                    scores[f"{k}_{seed}"]=v
            if k in ("loop","no_attention") and ablate:
                name="uniform_time" if k=="loop" else "uniform_both"
                scores[name]=predict(nets[model],x,True).mean(0).reshape(scores[k].shape)
    return {k:s.astype(float) for k,s in scores.items()},times


def cutoff(neg):
    if not len(neg):
        return np.inf
    return float(np.nextafter(float(np.sort(neg)[::-1][len(neg)//100]),np.inf))


def calibrate(s,owner):
    neg=owner[:,None]!=np.arange(s.shape[1])
    return cutoff(s[neg&np.isfinite(s)])


def counts(s,o,c):
    ok=np.isfinite(s)
    pos=o[:,None]==np.arange(s.shape[1])
    hits=(s>=c)&ok
    n,m=int(pos.sum()),int((~pos).sum())
    h,f=int(hits[pos].sum()),int(hits[~pos].sum())
    a,b=int(ok[pos].sum()),int(ok[~pos].sum())
    tail=calibrate(s,o)
    return dict(owners=n,wrong=m,scored=[a,b],hits=h,flags=f,owner_rate=h/n,
                wrong_rate=f/m,wrong_scored=f/b if b else None,owner_scored=h/a if a else None,
                auc=float(roc_auc_score(pos[ok],s[ok])) if a and b else None,
                rank_hits_1pct=int((s[pos]>=tail).sum()) if b else None,
                rank_flags_1pct=int((s[~pos]>=tail).sum()) if b else None)


def paired(s,b,o,c,d):
    y=o[:,None]==np.arange(s.shape[1])
    new,old=s>=c,b>=d
    change={}
    for name,mask in (("owner",y),("wrong",~y)):
        common=mask&np.isfinite(s)&np.isfinite(b)
        change[name]=dict(common=int(common.sum()),gained_support=int((mask&np.isfinite(s)&~np.isfinite(b)).sum()),
                         lost_support=int((mask&~np.isfinite(s)&np.isfinite(b)).sum()),
                         accepted_only_loop=int((mask&new&~old).sum()),accepted_only_control=int((mask&old&~new).sum()),
                         both_accept=int((mask&new&old).sum()),common_accept=[int((new&common).sum()),int((old&common).sum())])
    return change


def summarize(scores,o,cuts):
    return {k:counts(s,o,cuts[k]) for k,s in scores.items()}


def compare(scores,o,cuts):
    return {k:paired(scores["loop"],s,o,cuts["loop"],cuts[k]) for k,s in scores.items() if k!="loop"}


def select(matrices,keep):
    return {k:v[keep] for k,v in matrices.items()}


def calculate(root):
    os.umask(0o077)
    torch.set_num_threads(2)
    nets=readers(root)
    report={}
    for role,variant,name in (("cal","main","cal"),("test","main","test"),("test","pose","pose"),
                              ("return","main","return"),("return","exchange","exchange")):
        p=load(root,role,variant=variant)
        refs,o,groups,rows=p
        scores,cost=run(p,nets,26 if role=="return" else 4,variant=="main")
        support={}
        for arm in ("native","matched"):
            alt=load(root,role,arm,variant)
            np.testing.assert_array_equal(alt[1],o)
            np.testing.assert_array_equal(alt[2],groups)
            scores[arm]=legacy(alt).astype(float)
            support[arm]=int((~np.isfinite(alt[0][:,:,0]).any(1)).sum())
        support["independent"]=int((~np.isfinite(refs[:,:,0]).any(1)).sum())
        scores["legacy_060"]=scores["native"]
        np.savez(root/f"{name}-scores.npz",owner=o,group=groups,**scores)
        if name=="cal":
            cuts={k:calibrate(s,o) for k,s in scores.items()}
            cuts["legacy_060"]=.60
            report["cuts"]={k:v if np.isfinite(v) else None for k,v in cuts.items()}
        r=report[name]=dict(enrollment_failures=support,seconds=cost)
        masks={k:groups==k for k in np.unique(groups)}
        if name in ("test","cal"):
            masks["primary"]=np.isin(groups,["cam1","cam2","cam3","cam4"])
        for key,mask in masks.items():
            sub=select(scores,mask)
            r[key]=dict(results=summarize(sub,o[mask],cuts),paired=compare(sub,o[mask],cuts))
        if name=="test":
            main=masks["primary"]
            present=np.isfinite(rows[main,:,0])
            r["primary"]["usable_frames_histogram"]=np.bincount(present.sum(1),minlength=33).tolist()
            # Every frame usable in both routes. Same enrollment positions, same probes.
            old=load(root,"test","native")
            filtered=[]
            for index in (0,3):
                keep=np.isfinite(p[index][...,0])&np.isfinite(old[index][...,0])
                filtered.append(keep[...,None])
            def common(q):
                return np.where(filtered[0],q[0],np.nan),o,groups,np.where(filtered[1],q[3],np.nan)
            overlap,_=run(common(p),nets,ablate=False)
            overlap["native"]=legacy(common(old)).astype(float)
            r["common_frame_control"]=summarize(select(overlap,main),o[main],cuts)
        print(name,"done",flush=True)
    return report


if __name__=="__main__":
    results=calculate(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
