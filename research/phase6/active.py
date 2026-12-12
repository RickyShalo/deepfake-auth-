"""Choose one of three later frames from inexpensive previews. No labels in selector."""
import json
from pathlib import Path
import sys
import numpy as np
from .observe import unit
from .panels import load
from .study import counts,calibrate


def choices(aux,available,seed):
    # Only box, detector confidence and aligned-pixel contrast enter q.
    q,xy,w=aux[:,:,0],aux[:,:,2:4],aux[:,:,4]
    quality=np.where(available,q,-1.)[:,1:]
    dist=np.linalg.norm(xy[:,1:]-xy[:,:1],axis=2)/np.maximum(.03,w[:,:1])
    reward=np.where(available[:,1:],quality*np.exp(-.7*np.nan_to_num(dist)), -1)
    n=len(aux)
    return dict(first=np.zeros(n,int),middle=np.ones(n,int),latest=np.full(n,2,int),
                random=np.random.default_rng(seed).integers(0,3,n),quality=quality.argmax(1),
                adaptive=reward.argmax(1))


def bursts(panel):
    g,o,labels,x=panel
    keep=np.isin(labels,["cam1","cam2","cam3","cam4"])
    rows=x[keep].reshape(-1,4,x.shape[-1])
    return g,np.repeat(o[keep],8),rows


def measure(panel):
    g,o,rows=bursts(panel)
    valid=np.isfinite(rows[...,0])
    ref=unit(np.nansum(g[:,:,:128],axis=1))
    policies=choices(rows[:,:,-9:],valid,619)
    z=np.nan_to_num(rows[:,:,:128])
    both=(unit(z[:,:1]+z[:,1:])@ref.T).astype(float)
    no_ref=~np.isfinite(g[...,0]).any(1)
    both[:,:,no_ref]=np.nan
    both[~(valid[:,:1]|valid[:,1:])]=np.nan
    before=(z[:,0]@ref.T).astype(float)
    before[:,no_ref]=np.nan
    before[~valid[:,0]]=np.nan
    ix=np.arange(len(o))
    outputs={k:(both[ix,j],valid[ix,j+1]) for k,j in policies.items()}
    return o,valid,before,outputs,policies


def experiment(root):
    o,_,_,out,_=measure(load(root,"cal"))
    c=calibrate(out["middle"][0],o)
    o,v,before,out,policies=measure(load(root,"test"))
    r=dict(threshold=c,bursts=len(o),initial=counts(before,o,c),previews=3*len(o),extra_slots=len(o),
           different_choices=int((policies["quality"]!=policies["adaptive"]).sum()))
    pos=o[:,None]==np.arange(before.shape[1])
    for key,(s,found) in out.items():
        r[key]=dict(**counts(s,o,c),extra_measured=int(found.sum()),
                    support_recovered=int((~v[:,0]&found).sum()),
                    decisions_recovered=int(((s>=c)&~(before>=c)&pos).sum()),
                    decisions_lost=int(((before>=c)&~(s>=c)&pos).sum()))
    possible=np.any([out[k][0]>=c for k in ("first","middle","latest")],axis=0)
    r["oracle_hits_flags"]=[int(possible[pos].sum()),int(possible[~pos].sum())]
    return r


if __name__=="__main__":
    print(json.dumps(experiment(Path(sys.argv[1])),indent=2,allow_nan=False))
