"""Scheduled episodes for within-source, participant-disjoint temporal diagnostics."""
from pathlib import Path

import torch
import numpy as np

from research.phase6.observe import unit, DIM
from research.phase6.loop import conventional
from .model import motion_fit, trace, features


def load(root):
    out = []
    for source,n,b,t in (("walk",13,4,32),("visit",21,2,26)):
        with np.load(Path(root)/f"{source}.npz", allow_pickle=False) as f:
            group = {k:f[k].astype("f") for k in ("x","extra","ref","refextra")}
        for k,shape in (("x",(n,b,t,DIM)),("ref",(n,3,DIM)),
                        ("extra",(n,b,t,12,128)),("refextra",(n,3,12,128))):
            if group[k].shape!=shape:
                raise ValueError((source, k,group[k].shape))
        group["period"] = 4 if source=="walk" else 26
        out.append(group)
    return out


def subset(groups, indices):
    return [{k: v[idx] if isinstance(v,np.ndarray) else v for k,v in g.items()}
            for g,idx in zip(groups, indices)]


def edited(group, who, visit, style, length):
    """No change to the final measured target for any context comparison."""
    x, e = group["x"],group["extra"]
    if style in ("walk","ordinary"):
        return x[who,visit],e[who,visit]
    def build(a):
        s = a[who,visit,:11+length].copy()
        if style=="change":
            s[:8] = a[who-1,visit,:8]
        s[8:11] = np.nan
        if style=="absent":
            s[11:] = np.nan
        if style=="blank_history":
            s[:-1] = np.nan
        if style=="reverse":
            s[:-1] = s[:-1][::-1].copy()
        if style=="repeat":
            s[:8] = s[0]
        if style=="shuffle":
            idx = np.r_[0:8,11:len(s)-1]
            s[idx] = s[np.random.default_rng(761).permutation(idx)]
        if style=="one_bad":
            s[-2] = a[who-1,visit,len(s)-2]
        return s
    return build(x),build(e)


def baselines(ref, rows):
    scores = conventional(ref,rows)
    scores["last4"] = conventional(ref,rows[-4:])["norm"]
    observed = np.where(np.isfinite(rows[:,0]))[0]
    z = rows[observed,:128]
    breaks = np.where((z[:-1]*z[1:]).sum(1)<.36)[0]+1
    usable = rows[observed[breaks[-1]:]] if len(breaks) else rows
    scores["fixed"] = conventional(ref,usable)["norm"]
    return scores,observed[breaks]


def panel(group, coef, style, length=4, controls=False):
    g, b = group["x"].shape[:2]
    pairs,old,targets,boundaries,match,usable,track = [],[],[],[],[],[],[]
    for who in range(g):
        for j in range(b):
            x,e = edited(group,who,j,style,length)
            calls = [lambda t=t:(x[t],e[t]) for t in range(len(x))]
            traced = trace(calls,coef,group["period"],[])
            a,c = features(group["ref"],group["refextra"],traced,group["period"])
            # Label only actual digitally constructed post-gap boundaries.
            label = np.full(a.shape[:2],-1.,dtype="f")
            if style in ("same","change"):
                label[:,11] = float(style=="same")
            pairs.append(a)
            old.append(c)
            targets.append(np.arange(g)==who)
            boundaries.append(label)
            usable.append(np.isfinite(traced[0][-1,0]))
            if controls:
                scores,changes = baselines(group["ref"],traced[0])
                match.append(scores)
                track.append(changes)
    data = [torch.as_tensor(np.concatenate(v),dtype=torch.float32) for v in (pairs,old,targets,boundaries)]
    return dict(data=data,n=g,b=b,style=style,usable=np.asarray(usable),fixed=track,
                controls={k:np.stack([a[k] for a in match]).astype(float) for k in match[0]} if controls else {})


def combine(groups,coef):
    panels = []
    for group in groups:
        if group["period"]==4:
            panels.append(panel(group,coef,"walk"))
        else:
            for length in (1,4):
                for style in ("same","change"):
                    panels.append(panel(group,coef,style,length))
    result = []
    for j,parts in enumerate(zip(*(p["data"] for p in panels))):
        if j==2:
            result.append(torch.cat(parts))
            continue
        # Right padding is ignored by the pooled endpoint. GRU state at earlier
        # measurements cannot depend on the unobserved trailing slots.
        sizes = [torch.full((len(a),32-a.shape[1],*a.shape[2:]),-1. if j==3 else 0.) for a in parts]
        result.append(torch.cat([torch.cat((a,pad),dim=1) for a,pad in zip(parts,sizes)]))
    return result
