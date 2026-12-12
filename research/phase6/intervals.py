"""Paired participant bootstrap. Repeated copies never create wrong-person labels."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .learn import fit,predict
from .panels import load,features
from .study import PRIMARY


def weights(n,rng):
    return np.bincount(rng.integers(0,n,n),minlength=n)


def pair_weights(owner,w):
    pos=owner[:,None]==np.arange(len(w))
    return np.where(pos,1,w[None,:])*w[owner,None]


def rates(cal,test,co,to,cw,tw):
    pos=co[:,None]==np.arange(len(cw))
    mask=np.isfinite(cal)&~pos
    neg=np.repeat(cal[mask],pair_weights(co,cw)[mask])
    if not len(neg):
        return np.full(3,np.nan)
    c=np.nextafter(float(np.sort(neg)[::-1][len(neg)//100]),np.inf)
    w=pair_weights(to,tw)
    y=to[:,None]==np.arange(len(tw))
    flagged=w*(test.astype(float)>=c)
    valid=(w*np.isfinite(test))[~y].sum()
    return np.array([flagged[y].sum()/w[y].sum(),
                     flagged[~y].sum()/valid if valid else np.nan,c])


def bounds(x):
    a=np.asarray(x)
    return dict(valid=int(np.isfinite(a).sum()),ci95=np.nanpercentile(a,[2.5,97.5]).tolist())


def stats(root):
    rng=np.random.default_rng(61917)
    with np.load(root/"cal-scores.npz") as f:
        cal=dict(f)
    with np.load(root/"test-scores.npz") as f:
        use=np.isin(f["group"],["cam1","cam2","cam3","cam4"])
        test={k:f[k][use] for k in f.files}
    co,to=cal["owner"],test["owner"]
    n,m=cal["loop"].shape[1],test["loop"].shape[1]
    keys=("loop",*PRIMARY,"quality","native","matched","no_update","no_attention","open","uniform_time","uniform_both")
    draws=[(weights(n,rng),weights(m,rng)) for _ in range(2000)]
    result={}
    for k in keys:
        observed=rates(cal[k],test[k],co,to,np.ones(n,int),np.ones(m,int))
        reps=np.array([rates(cal[k],test[k],co,to,cw,tw) for cw,tw in draws])
        if k=="loop":
            baseline=observed
            ref=reps
        keep=to[:,None]==np.arange(m)
        change=((test["loop"]>=baseline[2]).astype(int)-(test[k]>=observed[2]))[keep]
        result[k]=dict(point=observed.tolist(),owner=bounds(reps[:,0]),wrong=bounds(reps[:,1]),
                       cut=bounds(reps[:,2]),delta_owner=bounds(ref[:,0]-reps[:,0]),
                       delta_wrong=bounds(ref[:,1]-reps[:,1]),
                       relative_owner=float(baseline[0]/observed[0]-1) if observed[0]>0 else None,
                       people_gain_tie_loss=[int((np.sign(np.bincount(to,weights=change))==j).sum()) for j in (1,0,-1)])
    return result


def refits(root):
    torch.set_num_threads(2)
    rng=np.random.default_rng(61918)
    panels=[load(root,k) for k in ("train","cal","test")]
    x,y=features(panels[0])
    data=[features(p)[0] for p in panels[1:]]
    o,co,to=[p[1] for p in panels]
    ix=np.isin(panels[2][2],["cam1","cam2","cam3","cam4"])
    with np.load(root/"cal-scores.npz") as c,np.load(root/"test-scores.npz") as s:
        fixed=c["norm"],s["norm"][ix]
    samples=[]
    for _ in range(120):
        a,b,c=weights(13,rng),weights(10,rng),weights(16,rng)
        net,_=fit(x,y,"loop",17,25,weights=pair_weights(o,a).ravel())
        cal,test=[predict([net],v)[0].reshape(len(i),-1) for v,i in zip(data,(co,to))]
        new=rates(cal,test[ix],co,to[ix],b,c)
        old=rates(*fixed,co,to[ix],b,c)
        samples.append([*new,new[0]-old[0],new[1]-old[1]])
    return {k:bounds(a) for k,a in zip(("owner","wrong","cut","owner_vs_norm","wrong_vs_norm"),np.array(samples).T)}


if __name__=="__main__":
    root=Path(sys.argv[1])
    print(json.dumps(dict(fixed=stats(root),refit=refits(root)),indent=2,allow_nan=False))
