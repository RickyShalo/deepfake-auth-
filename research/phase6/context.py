"""Held-final measurements, dependence, order, recovery and diagnostic ceilings."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from .loop import Track
from .panels import load,features
from .study import run,readers,calibrate,counts,summarize,compare
from .learn import predict


def score(p,nets,period=4,mode="loop"):
    vals,_=features(p,"loop" if mode=="loop" else "open",period)
    return predict(nets[mode],vals).mean(0).reshape(len(p[1]),len(p[0])).astype(float)


def main_cams(root,name):
    g,o,l,z=load(root,name)
    mask=np.isin(l,["cam1","cam2","cam3","cam4"])
    return g,o[mask],l[mask],z[mask]


def endpoint(panel,nets):
    g,o,l,z=panel
    short=g,o,l,z[:,4:8]
    scores,_=run(short,nets,ablate=False)
    final=np.isfinite(z[:,7,0])
    for v in scores.values():
        v[~final]=np.nan
    return scores


def context(root,nets):
    cal=main_cams(root,"cal")
    test=main_cams(root,"test")
    cuts={k:calibrate(s,cal[1]) for k,s in endpoint(cal,nets).items()}
    same=endpoint(test,nets)
    g,o,l,z=test
    final=np.isfinite(z[:,7,0])
    r=dict(fixed_final=int(final.sum()),results=summarize(same,o,cuts),paired=compare(same,o,cuts))
    r["cuts"]={k:(v if np.isfinite(v) else None) for k,v in cuts.items()}
    base=z[:,4:8]
    reversed_order=base[:,[2,1,0,3]]
    absent=base.copy()
    absent[:,:3]=np.nan
    cyclic=base.copy()
    cyclic[:,:3]=np.roll(base,4,axis=0)[:,:3]
    # Exact duplicate suppression leaves one original read at the final position.
    duplicate=np.repeat(base[:,3:],4,axis=1)
    repeated_first=base[:,[0,0,0,3]].copy()
    repeated_first[:,1:3]=np.nan
    for what,section in (("reversed",reversed_order),("absent",absent),("other",cyclic),
                         ("duplicate_unfiltered",duplicate),("duplicate_once",absent),
                         ("one_old",repeated_first)):
        v=score((g,o,l,section),nets)
        v[~final]=np.nan
        b=same["loop"]
        keep=np.isfinite(v)&np.isfinite(b)
        c=cuts["loop"]
        r[what]=dict(**counts(v,o,c),mean_abs_score_change=float(abs(v-b)[keep].mean()),
                     changed=int(((v>=c)!=(b>=c))[keep].sum()))
    return r


def forecasting(series,period):
    e=[]
    turns=[]
    for rows in series:
        tracker=Track()
        last=None
        for t,row in enumerate(rows):
            prior=tracker.predict(t%period==0)
            info=tracker.observe(prior,row,"loop")
            if info is not None and prior is not None:
                now=row[-7:-5]
                e.append([np.linalg.norm(prior[2]-now),np.linalg.norm(last[-7:-5]-now),
                          1-prior[0]@row[:128],1-last[:128]@row[:128]])
                turns.append(np.ptp(info[0]))
            last=row
    return dict(neighbors=len(e),average_forecast_persistence_center_embedding=np.mean(e,0).tolist(),
                mean_patch_weight_range=float(np.mean(turns)))


def shuffle(panel,nets,cuts,period):
    g,o,l,z=panel
    a=score(panel,nets,period)
    v=z.copy()
    rng=np.random.default_rng(6502)
    # Preserve the common final slot and all missing slots. Shuffle valid prefix contents.
    for rows in v:
        idx=np.flatnonzero(np.isfinite(rows[:-1,0]))
        rows[idx]=rows[rng.permutation(idx)]
    out={}
    for k in ("loop","learned_set","recurrent"):
        before=a if k=="loop" else score(panel,nets,period,k)
        b=score((g,o,l,v),nets,period,k)
        c=cuts[k]
        out[k]=dict(**counts(b,o,c),max_logit_shift=float(np.nanmax(abs(b-before))),
                    mean_logit_shift=float(np.nanmean(abs(b-before))),
                    flips=int(((b>=c)!=(before>=c)).sum()))
    return out


def switch(panel,nets,c):
    """Digitally joined, disjoint people. Measure attribution to new and former heads."""
    g,o,l,z=panel
    # Every person has the same number of chronologically indexed clips here.
    block=len(z)//len(g)
    other=np.roll(z,block,axis=0)
    past=np.roll(o,block)
    out={}
    for t in (1,4,8,16):
        changed=z.copy()
        changed[:,:t]=other[:,:t]
        for name,frames in (("switch",changed),("blank",np.concatenate(
                [np.full_like(z[:,:t],np.nan),z[:,t:]],axis=1))):
            s=score((g,o,l,frames),nets,26 if block==2 else 4)
            stay=np.isfinite(frames[:,t:,0]).any(1)
            prev=np.isfinite(other[:,:t,0]).any(1)
            use=stay&prev
            out[name+str(t)]=dict(common=int(use.sum()),new_hits=int((s[use,o[use]]>=c).sum()),
                                 stale_hits=int((s[use,past[use]]>=c).sum()),
                                 no_new_evidence=int((~stay).sum()),
                                 stale_when_no_new=int((s[~stay,past[~stay]]>=c).sum()))
    return out


def evaluate(root,report):
    torch.set_num_threads(2)
    nets=readers(root)
    cuts={k:np.inf if v is None else v for k,v in report["cuts"].items()}
    out=dict(endpoint=context(root,nets))
    for name,p,period in (("walk",main_cams(root,"test"),4),("return",load(root,"return"),26)):
        out[name]=dict(forecast=forecasting(p[3],period),shuffle=shuffle(p,nets,cuts,period),
                       switch=switch(p,nets,cuts["loop"]))
    g,o,l,z=load(root,"return")
    stress=np.load(root/"stress.npz")["x"]
    test=g,o[l=="visit2"],l[l=="visit2"],stress
    r,_=run(test,nets,26,False)
    out["compound"]=summarize(r,test[1],cuts)
    out["compound_paired"]=compare(r,test[1],cuts)
    # A full absence test is distinct from the missing earlier evidence study.
    clean=z[l=="visit2",:4].copy()
    clean[:,:3]=np.nan
    for count in (3,4):
        s=score((*test[:3],clean[:,:count]),nets,26)
        out["blank_then_observed"+str(count)]=counts(s,test[1],cuts["loop"])
    return out


if __name__=="__main__":
    print(json.dumps(evaluate(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text())),
                     allow_nan=False,indent=2))
