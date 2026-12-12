"""Small supervised readouts. Never make pairs spanning people in different roles."""
import json
import os
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from .pairs import make, positions, take, labels, SPLITS, ROOT

HEADS={
    "scalar":["coarse"],
    "regional":["patch"+str(i) for i in range(6)],
    "region_fusion":["coarse"]+["patch"+str(i) for i in range(6)],
    "low_fusion":["coarse"]+["lowpatch"+str(i) for i in range(6)],
    "multi":["coarse","norm","HH224_last","patch","grid56","grid28","grid14","grid7"],
    "multi_low":["coarse","norm","LL224_last","lowpatch","grid56","grid28","grid14","grid7"],
    "context":["coarse","norm","HH224_last","patch","grid56","grid28","grid14","grid7","outside","scene"],
    "early_only":["grid56","grid28","grid14","grid7"],
    "non_sface":["HH224_early","HH224_mid","HH224_last","patch"],
    "two":["coarse","eyes"],
    "distributed_read":["coarse","distributed"],
    "low_two":["coarse","lowpatch0","lowpatch1"],
}
TRIALS=(.01,.1,1.)
SIZES=((0,2,2),(2,2,4),(4,4,8),(6,6,13),(9,9,20))


def stack(d,keys):
    return np.stack([d[k] for k in keys],-1)


def rows(tables,indices,keys):
    parts=[]
    for name,ids in indices.items():
        if not len(ids):
            continue
        s={k:take(tables[name][k],ids) for k in keys}
        x=stack(s,keys)
        y=labels(s[keys[0]])
        valid=np.isfinite(x).all(-1)
        parts.append((x[valid],y[valid]))
    return tuple(np.concatenate(a) for a in zip(*parts))


def fit(x,y,c):
    avg=x.mean(0)
    scale=x.std(0).clip(1e-6)
    model=LogisticRegression(C=c,class_weight="balanced",solver="lbfgs",tol=1e-9,max_iter=300)
    model.fit((x-avg)/scale,y)
    weights=model.coef_[0]/scale
    return np.r_[weights,model.intercept_[0]-avg@weights]


def loss(model,data):
    x,y=data
    err=np.logaddexp(0,np.where(y,-1.,1.)*(x@model[:-1]+model[-1]))
    return float((err[y].mean()+err[~y].mean())/2)


def train(tables,root=ROOT):
    start=perf_counter()
    train={k:positions(k,0) for k in tables}
    valid={k:positions(k,1) for k in tables}
    dev={k:np.r_[train[k],valid[k]] for k in tables}
    report={}
    saved={}
    for name,keys in HEADS.items():
        a,b=rows(tables,train,keys),rows(tables,valid,keys)
        candidates=[fit(*a,c) for c in TRIALS]
        losses=[loss(net,b) for net in candidates]
        c=TRIALS[np.argmin(losses)]
        report[name]=dict(penalty_inverse=c,val=losses,fit=[loss(net,a) for net in candidates],
                          validation_claims=len(b[1]),fit_claims=len(a[1]))
        if name in ("multi","scalar","non_sface","region_fusion","context"):
            curve={}
            for sizes in SIZES:
                fits=[]
                for seed in (17,41,83):
                    rng=np.random.default_rng(seed)
                    subset={k:rng.permutation(train[k])[:n] for k,n in zip(SPLITS,sizes)}
                    xy=rows(tables,subset,keys)
                    head=fit(*xy,c)
                    fits.append([loss(head,xy),loss(head,b)])
                curve[sum(sizes)]=fits
            report[name]["train_and_validation"]=curve
        saved[name]=fit(*rows(tables,dev,keys),c)
    # Gate based only on support and ambiguity of a coarse measurement.
    # Each directed claim gets its own decision to read the two eye regions.
    saved["order"]=np.argsort(-saved["region_fusion"][1:7])[:2]
    np.savez(root/"heads.npz",**saved)
    report["seconds"]=perf_counter()-start
    return report


def augment(table,width,gwidth,root=ROOT):
    d=table.copy()
    with np.load(root/"heads.npz") as archive:
        weights=dict(archive)
    for name,keys in HEADS.items():
        w=weights[name]
        d[name]=stack(d,keys)@w[:-1]+w[-1]
    order=weights["order"]
    d["learned_pair"]=np.mean([d["patch"+str(i)] for i in order],axis=0)
    # Use the most discrepant two coarse regions. This is a replay of
    # potential measurements, never selecting on the fine-detail scores.
    idx=stack(d,["early"+str(i) for i in range(6)]).argsort(-1)[...,:2]
    for prefix in ("patch","lowpatch"):
        v=stack(d,[prefix+str(i) for i in range(6)])
        d["uncertain_"+prefix]=np.take_along_axis(v,idx,-1).mean(-1)
    gate=(width[:,:,None]>=112)&(gwidth[None,None,:]>=112)&(abs(d["scalar"])<3)
    d["adaptive"]=np.where(gate,d["two"],d["scalar"])
    return d,gate


if __name__=="__main__":
    os.umask(0o077)
    tables={name:make(name)[0] for name in SPLITS}
    print(json.dumps(train(tables),allow_nan=False,indent=2))
