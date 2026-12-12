"""Within-source enrollment and probe comparisons, including failed slots."""
import warnings
from pathlib import Path
import numpy as np
from .sense import ROOT, unit
from .scales import SIZES, KEYS

SPLITS={"walk":(9,13,13,13),"visit":(9,13,17,21),"lamps":(20,30,42,54)}


def positions(name,role):
    end=SPLITS[name]
    return np.arange((0,*end)[role],end[role])


def take(s,ids):
    return s[ids][:,:,ids]


def labels(s):
    return np.broadcast_to(np.eye(s.shape[0],dtype=bool)[:,None],s.shape)


def pooled(x):
    v=unit(np.nansum(x,axis=-2))
    return np.where(np.isfinite(x[...,0]).any(-1)[...,None],v,np.nan)


def scores(query,gallery):
    return np.einsum("nqd,md->nqm",query,gallery,optimize=True).astype(float)


def make(name,root=ROOT):
    with np.load(root/(name+".npz")) as f:
        ref=f["ref"]
        x=f["x"]
        n,b,t,_=x.shape
        nr=ref.shape[1]
        full=np.concatenate((ref,x.reshape(n,b*t,-1)),1)
        regions=np.concatenate((f["refextra"],f["extra"].reshape(n,b*t,12,128)),1)
        width=f["meta"][...,0]
        grids={k:f[k] for k in f.files if k.startswith("grid")}
    if name=="visit":
        selected=nr+np.array([0,8,16,26,34,42])
        splits=(6,1)
    else:
        selected=np.arange(nr,nr+b*t)
        splits=(b,t)
    def pair(v):
        return pooled(v[:,:nr]),pooled(v[:,selected].reshape(n,*splits,-1))
    def single(v):
        g,q=pair(v)
        return scores(q,g)
    z=full[...,:128]
    g,q=pair(z)
    s={"coarse":scores(q,g),"norm":scores(pair(z*full[...,-3:-2]**2)[1],g),
       "summary7":single(full[...,128:-9])}
    for k,v in grids.items():
        s[k]=single(v)
    with np.load(root/(name+"-large.npz")) as big:
        for key in ("inside","outside","scene","native_last","shift_last","wide_last"):
            s[key]=single(big[key])
        for size in SIZES:
            for level in KEYS:
                key=str(size)+"_"+level
                sides={a:pair(big[a+key]) for a in "HL"}
                for a in sides:
                    for c in sides:
                        s[a+c+key]=scores(sides[c][1],sides[a][0])
        for mode,v in (("patch",regions[:,:,:6]),("lowpatch",big["lowpatch"]),("early",regions[:,:,6:])):
            for j in range(6):
                s[mode+str(j)]=single(v[:,:,j])
            s[mode]=np.mean([s[mode+str(j)] for j in range(6)],axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        w=np.nanmedian(width[:,selected].reshape(n,*splits),axis=-1)
        gw=np.nanmedian(width[:,:nr],axis=-1)
    # Fixed or random two-region inspection. Matched queries and references.
    s["eyes"]=(s["patch0"]+s["patch1"])/2
    s["distributed"]=(s["patch0"]+s["patch5"])/2
    order=np.random.default_rng(7124).random((*w.shape,6)).argsort(-1)[...,:2]
    patch=np.stack([s["patch"+str(i)] for i in range(6)],-1)
    s["random"]=np.take_along_axis(patch,order[:,:,None,:],-1).mean(-1)
    support=np.isfinite(s["coarse"])
    for k,a in s.items():
        if k!="scene":
            assert np.array_equal(np.isfinite(a),support),k
    return s,w,gw
