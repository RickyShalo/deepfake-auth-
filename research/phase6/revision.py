"""Exploration after observing stale identity under splices. No updates to gallery or weights."""
import json
from pathlib import Path
import sys
import torch
import numpy as np
from .context import main_cams,score
from .learn import fit,predict,SEEDS
from .panels import load,features,baselines
from .study import readers,calibrate,counts


def boundaries(root):
    _,people,cameras,data=main_cams(root,"train")
    if (people==np.roll(people,4)).any() or not np.array_equal(cameras,np.roll(cameras,4)):
        raise ValueError("bad negative pairing")
    rows=data[...,:128]
    np.testing.assert_allclose(np.linalg.norm(rows[np.isfinite(rows[...,0])],axis=-1),1.,atol=2e-6)
    x=rows.reshape(-1,4,128)
    alt=np.roll(rows,4,axis=0).reshape(x.shape)
    sim=[(x[:,:-1]*s[:,1:]).sum(-1) for s in (x,alt)]
    a,b=[s[np.isfinite(s)] for s in sim]
    grid=np.arange(-20,81)/100
    correct=.5*((a[:,None]>=grid).mean(0)+(b[:,None]<grid).mean(0))
    i=correct.argmax()
    return dict(same=len(a),changed=len(b),cut=grid[i],balanced=correct[i])


def resets(rows,cut):
    valid=np.isfinite(rows[...,0])
    if not valid.all():
        raise ValueError("splice diagnostic requires complete measurements")
    changes=(rows[:,1:,:128]*rows[:,:-1,:128]).sum(-1)<cut
    last=(changes*np.arange(1,rows.shape[1])).max(1)
    out=rows.copy()
    out[np.arange(rows.shape[1])[None,:]<last[:,None]]=np.nan
    return out,changes


def splice(root,nets,cuts):
    boundary=boundaries(root)
    g,o,l,z=load(root,"return")
    out={"training":boundary}
    previous=np.roll(o,2)
    if (previous==o).any() or not np.array_equal(l,np.roll(l,2)):
        raise ValueError("bad visit pairing")
    np.testing.assert_allclose(np.linalg.norm(z[...,:128],axis=-1),1.,atol=2e-6)
    for switch in (0,4,8,16,22,24,25):
        mix=z.copy()
        mix[:,:switch]=np.roll(z,2,axis=0)[:,:switch]
        cropped,changes=resets(mix,boundary["cut"])
        group=dict(transition_detected=int(changes[:,switch-1].sum()) if switch else None,
                   triggers=int(changes.sum()),clips_reset=int(changes.any(1).sum()))
        for k,x in (("full",mix),("cut",cropped),("last4",mix[:,-4:]),("oracle",mix[:,switch:])):
            c=cuts["loop"]
            s=score((g,o,l,x),nets,26)
            group[k]=dict(**counts(s,o,c),previous=int((s[np.arange(len(o)),previous]>=c).sum()))
        simple=baselines((g,o,l,mix[:,-4:]))
        for k in ("uniform","last_seen"):
            c=cuts[k]
            s=simple[k].astype(float)
            group[k]=dict(**counts(s,o,c),previous=int((s[np.arange(len(o)),previous]>=c).sum()))
        out[str(switch)]=group
    return out


def trained_shuffle(root):
    g,o,l,z=main_cams(root,"train")
    rng=np.random.default_rng(6502)
    for rows in z:
        idx=np.flatnonzero(np.isfinite(rows[:-1,0]))
        rows[idx]=rows[rng.permutation(idx)]
    cal=main_cams(root,"cal")
    test=main_cams(root,"test")
    out={}
    for k in ("loop","learned_set","recurrent"):
        mode="loop" if k=="loop" else "open"
        x,y=features((g,o,l,z),mode)
        nets=[fit(x,y,k,seed,25)[0] for seed in SEEDS]
        a,b=[predict(nets,features(p,mode)[0]).mean(0).reshape(len(p[1]),-1).astype(float) for p in (cal,test)]
        c=calibrate(a,cal[1])
        out[k]=dict(cut=c,**counts(b,test[1],c))
    return out


if __name__=="__main__":
    root=Path(sys.argv[1])
    torch.set_num_threads(2)
    cuts=json.loads(Path(sys.argv[2]).read_text())["cuts"]
    print(json.dumps(dict(changes=splice(root,readers(root),cuts),shuffle_fit=trained_shuffle(root)),indent=2,allow_nan=False))
