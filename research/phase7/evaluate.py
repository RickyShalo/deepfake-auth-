"""Frozen threshold transfer and paired development contrasts."""
from pathlib import Path
import json
import os
import warnings
import numpy as np
from sklearn.metrics import roc_auc_score
from .fit import augment
from .pairs import make, take, positions, labels, ROOT, SPLITS
from .sense import EDGES
from .scales import SIZES

MAIN="HH224_last"
LOW="LL224_last"


def cutoff(s):
    v=s[(~labels(s))&np.isfinite(s)]
    if not len(v):
        raise ValueError("no wrong comparison")
    return float(np.nextafter(float(np.sort(v)[::-1][len(v)//100]),np.inf))


def stats(s,c,mask=None):
    pos=labels(s)
    keep=np.isfinite(s)
    chosen=np.ones_like(pos) if mask is None else np.broadcast_to(mask if mask.ndim==3 else mask[...,None],s.shape)
    keep &= chosen
    hit=keep&(s>=c)
    a,b=int((pos&keep).sum()),int((~pos&keep).sum())
    g,h=int((hit&pos).sum()),int((hit&~pos).sum())
    r=dict(scheduled=[int((pos&chosen).sum()),int((~pos&chosen).sum())],
           measured=[a,b],matches=[g,h],scored_wrong_rate=h/b if b else None,
           owner_rate=g/int((pos&chosen).sum()) if (pos&chosen).any() else None)
    if a and b:
        r["auc"]=float(roc_auc_score(pos[keep],s[keep]))
        q=cutoff(np.where(keep,s,np.nan))
        r["tail1"]=[int(((s>=q)&k&keep).sum()) for k in (pos,~pos)]
    return r


def paired(a,b,c,d):
    valid=np.isfinite(a)
    old=np.isfinite(b)
    hit=a>=c
    base=b>=d
    n=int(labels(a).sum())
    result={}
    for name,y in (("owner",labels(a)),("wrong",~labels(a))):
        result[name]=dict(common=int((y&valid&old).sum()),support_gained=int((y&valid&~old).sum()),
                          support_lost=int((y&~valid&old).sum()),only_new=int((y&hit&~base).sum()),
                          only_control=int((y&base&~hit).sum()))
    g=int((labels(a)&hit).sum())
    h=int((labels(b)&base).sum())
    result.update(owner_delta=(g-h)/n,relative_owner=g/h-1 if h else None)
    return result


def one_sample(s,weight):
    pos=labels(s)
    return np.where(pos,1,weight[None,None,:])*weight[:,None,None]


def bounds(cal,test,new,old,reps=2000):
    rng=np.random.default_rng(705)
    n,m=len(cal[new]),len(test[new])
    items=[]
    for _ in range(reps):
        wc=np.bincount(rng.integers(n,size=n),minlength=n)
        wt=np.bincount(rng.integers(m,size=m),minlength=m)
        out=[]
        for key in (new,old):
            a,b=cal[key],test[key]
            neg=~labels(a)&np.isfinite(a)
            v=np.repeat(a[neg],one_sample(a,wc)[neg])
            if not len(v):
                break
            c=float(np.nextafter(float(np.sort(v)[::-1][len(v)//100]),np.inf))
            w=one_sample(b,wt)
            y=labels(b)
            denom=w[~y&np.isfinite(b)].sum()
            if not denom:
                break
            out.append([w[(b>=c)&y].sum()/w[y].sum(),w[(b>=c)&~y].sum()/denom])
        if len(out)==2:
            items.append(np.subtract(*out))
    if not items:
        return dict(valid=0)
    v=np.array(items)
    return dict(valid=len(items),delta_owner_wrong_ci975=np.percentile(v,[1.25,98.75],axis=0).T.tolist(),
                sd=v.std(0).tolist(),approx_people_for_5pp=int(np.ceil((3.083*v[:,0].std()/.05)**2*m)) if v[:,0].std()>0 else None)


def score(cal,test,w,gw,gate):
    cuts={k:cutoff(v) for k,v in cal.items()}
    out={}
    for k,s in test.items():
        out[k]=dict(cut=cuts[k],calibration=stats(cal[k],cuts[k]),test=stats(s,cuts[k]),
                    against_coarse=paired(s,test["coarse"],cuts[k],cuts["coarse"]))
    for k,s in test.items():
        if k.startswith(("HH","HL","LH","LL")):
            high="HH"+k[2:]
            out[k]["fixed_intact"]=stats(s,cuts[high])
            out[k]["against_intact"]=paired(s,test[high],cuts[k],cuts[high])
    primary=paired(test[MAIN],test[LOW],cuts[MAIN],cuts[LOW])
    primary.update(bounds(cal,test,MAIN,LOW))
    primary["fixed"]=paired(test[MAIN],test[LOW],cuts[MAIN],cuts[MAIN])
    diagnostic={}
    for name,detail in (("query",w),("gallery",np.broadcast_to(gw[None,None,:],test["coarse"].shape))):
        strata=np.digitize(detail,EDGES)
        diagnostic[name]={}
        for i in range(6):
            inside=(strata==i)&np.isfinite(detail)
            diagnostic[name][i]=dict(claims=int((inside if inside.ndim==2 else inside & labels(test["coarse"])).sum()),**{
                k:stats(test[k],cuts[k],inside) for k in ("coarse","norm",MAIN,LOW,"multi","adaptive")})
    return dict(results=out,primary=primary,bins=diagnostic,extra_pairs=int(gate.sum()),
                gate_pairs=int(np.isfinite(test['scalar']).sum()),
                enrollment_failures=int((~np.isfinite(gw)).sum()),
                no_usable_probe=int((~np.isfinite(w)).sum()))


def panels(root=ROOT):
    output={}
    for name in SPLITS:
        data,w,gw=make(name,root)
        table,gate=augment(data,w,gw,root)
        output[name]=table,w,gw,gate
    return output


def run(root=ROOT):
    datasets=panels(root)
    report={}
    for name,(table,w,gw,gate) in datasets.items():
        source="lamps" if name=="walk" else name
        cal={k:take(v,positions(source,2)) for k,v in datasets[source][0].items()}
        ids=np.arange(len(w)) if name=="walk" else positions(name,3)
        target={k:take(v,ids) for k,v in table.items()}
        report[name]=score(cal,target,w[ids],gw[ids],take(gate,ids))
        report[name]["calibrated_on"]=source
        report[name]["role"]="development refit reuse" if name=="walk" else "descriptive replay"
        np.savez(root/(name+"-claims.npz"),**target)
        np.savez(root/(name+"-cut.npz"),**cal)
    return report


if __name__=="__main__":
    os.umask(0o077)
    print(json.dumps(run(),allow_nan=False,indent=2))
