"""Prerecorded, equal-deadline observation choice with a small learned policy."""
import numpy as np
from research.phase6.observe import unit
from research.phase6.study import counts, calibrate
from .batch import subset


def views(group):
    n,b,t,d = group["x"].shape
    a = group["x"][:,:,:4*(t//4)].reshape(-1,4,d)
    owners = np.repeat(np.arange(n),b*(t//4))
    ok = np.isfinite(a[...,0])
    z = np.nan_to_num(a[...,:128])
    g = unit(np.nansum(group["ref"][...,:128],axis=1))
    assert np.isfinite(group["ref"][:,:,0]).any(1).all()
    combined = (unit(z[:,0:1]+z[:,1:])@g.T).astype(float)
    combined[~(ok[:,:1]|ok[:,1:])] = np.nan
    first = (z[:,0]@g.T).astype(float)
    first[~ok[:,0]] = np.nan
    return a[...,-9:],ok,owners,first,combined


def preview(aux,ok):
    # No descriptor, match score or feature magnitude. Alignment is required.
    q,p,x,y,w,c,_,contrast,edge = np.moveaxis(np.nan_to_num(aux),-1,0)
    change = np.hypot(x-x[:,:1],y-y[:,:1])/np.maximum(.03,w[:,:1])
    return np.stack([q,abs(p),w,c,contrast/32,edge/16,
                     np.minimum(2,change)*ok[:,:1],np.ones_like(q)],-1)[:,1:]


def learn(groups):
    x,y = [],[]
    for group in groups:
        aux,ok,o,_,all_scores = views(group)
        target = all_scores[np.arange(len(o)),:,o]
        x.append(preview(aux,ok)[ok[:,1:]])
        y.append(target[ok[:,1:]])
    x,y = np.concatenate(x),np.concatenate(y)
    return np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y)


def policies(aux,ok,coef):
    n = len(ok)
    quality = np.where(ok[:,1:],aux[:,1:,0],-np.inf)
    score = np.where(ok[:,1:],preview(aux,ok)@coef,-np.inf)
    return dict(first=np.zeros(n,int),middle=np.ones(n,int),last=np.full(n,2,int),
                random=np.random.default_rng(7215).integers(0,3,n),
                available=2-ok[:,1:][:,::-1].argmax(1),quality=quality.argmax(1),
                learned=score.argmax(1))


def run(groups):
    coef = learn(subset(groups,[slice(9)]*2))
    cal = subset(groups,[slice(13,17)]*2)[1]
    _,_,o,_,s = views(cal)
    c = calibrate(s[:,1],o)
    r = dict(cut=c)
    for key,g in (("walk",subset(groups,[slice(9,13)]*2)[0]),
                  ("visit",subset(groups,[slice(17,21)]*2)[1])):
        aux,ok,o,initial,all_scores = views(g)
        p = policies(aux,ok,coef)
        a = np.arange(len(o))
        any_match = np.any(all_scores>=c,axis=1)
        owner = o[:,None]==np.arange(len(g["x"]))
        out = dict(before=counts(initial,o,c),previews=3*len(o),extra=len(o),
                   differing_from_quality=int((p["quality"]!=p["learned"]).sum()),
                   oracle=[int(any_match[owner].sum()),int(any_match[~owner].sum())])
        for mode,k in p.items():
            s = all_scores[a,k]
            found = ok[a,1+k]
            out[mode] = dict(**counts(s,o,c),extra_found=int(found.sum()),
                             support_gained=int((found & ~ok[:,0]).sum()),
                             repaired=int(((s>=c)&~(initial>=c)&owner).sum()),
                             regressed=int((~(s>=c)&(initial>=c)&owner).sum()))
        r[key] = out
    return r
