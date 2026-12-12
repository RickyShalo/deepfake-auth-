"""Causal, claim-independent working state and fixed per-person memory."""
import numpy as np
from .observe import D, PATCH, TILES, unit


def parts(x):
    return x[..., :D],x[..., D:-9].reshape((*x.shape[:-1],TILES,PATCH)),x[..., -9:]


def attention(error):
    # Retain stable regions but bound the influence of the best-looking patch.
    a = np.exp(-4*np.clip(error,0,.8))
    return a/a.sum()


class Track:
    """Short time-scale appearance forecast. No enrollment or claim score here."""
    def __init__(self):
        self.state = None

    def predict(self,reset=False):
        if reset:
            self.state=None
        if self.state is None:
            return None
        z,tiles,position,velocity = self.state
        return z,tiles,position+velocity

    def observe(self,forecast,row,mode):
        if not np.isfinite(row).all():
            self.state=None
            return None
        z,tiles,aux = parts(row)
        center = aux[2:4]
        weight = np.ones(TILES)/TILES
        motion = mismatch = 0.
        vel = np.zeros(2)
        event = np.zeros(5)
        next_z,next_tiles = z,tiles
        if forecast is not None and mode!="no_prediction":
            expected,local,position = forecast
            errors = 1-(local*tiles).sum(1)
            motion = np.linalg.norm(center-position)/max(aux[4],.03)
            mismatch = 1-z@expected
            event = np.array([1,mismatch,min(3,motion),errors.mean(),errors.std()])
            if mode not in ("open","no_attention"):
                weight=attention(errors)
            if mode not in ("open","no_update"):
                # Retain stable observations. At a break start a new local track.
                retain = .55 if mismatch<.65 and motion<.75 else 0.
                next_z = unit(z*(1-retain)+expected*retain)
                keep = (retain*np.minimum(1,TILES*weight))[:,None]
                next_tiles = unit(tiles*(1-keep)+local*keep)
                vel = .6*(center-self.state[2]) if retain else vel
        self.state=next_z,next_tiles,center,vel
        return weight,event


def gallery(refs):
    z,tiles,aux = parts(refs)
    ok = np.isfinite(z[...,0])
    return unit(np.nansum(z,axis=1)),np.nan_to_num(z),np.nan_to_num(tiles),np.nan_to_num(aux[...,1]),ok


def pair_features(ref,rows,mode="loop",period=4,log=None):
    """Consume rows only after each forecast. Invalid slots retain their timestamps."""
    mean,stored,maps,yaw,valid = ref
    tracker=Track()
    output=[]
    stream=iter(rows)
    for t in range(len(rows)):
        forecast=None if mode=="no_prediction" else tracker.predict(reset=t%period==0)
        if log is not None:
            log.append(dict(slot=t,expected=None if forecast is None else forecast[2].tolist()))
        row=next(stream)
        measured=tracker.observe(forecast,row,mode)
        if measured is None:
            output.append(np.zeros((len(mean),17),"f"))
            continue
        weights,event=measured
        z,tiles,aux=parts(row)
        # Predictive reliability can affect use of actual evidence, never impute its value.
        by_view=stored@z
        viewpoint=np.exp(-np.minimum(abs(yaw-aux[1]),2)/.32)*valid
        viewpoint/=np.maximum(viewpoint.sum(1,keepdims=True),1e-8)
        local=np.einsum('grtd,td,t,gr->g',maps,tiles,weights,viewpoint,optimize=True)
        scores=np.column_stack((mean@z,(by_view*viewpoint).sum(1),np.where(valid,by_view,-1).max(1),local))
        # Only the feedback arm uses innovations to change the learned temporal weights.
        if log is not None:
            log[-1].update(measured=aux[2:4].tolist(),innovation=event.tolist(),focus=weights.tolist())
        if mode in ("open","no_prediction"):
            event=np.zeros(5)
        q,p,_,_,w,conf,norm,contrast,edge=aux
        meta=[1,q,min(abs(p),2),w,conf,norm,contrast,edge,*event]
        output.append(np.column_stack((scores,np.broadcast_to(meta,(len(mean),len(meta))))))
    return np.stack(output,axis=1).astype("f")


def conventional(refs,rows):
    """A common frame schedule with explicit zero support. Each score uses only valid views."""
    z=rows[:,:D]
    ok=np.isfinite(z[:,0])
    g,views,_,_,valid=gallery(refs)
    result={}
    for name,index in (("current",np.arange(len(z))==len(z)-1),("history",np.arange(len(z))<len(z)-1),
                       ("uniform",np.ones(len(z),bool))):
        used=ok&index
        result[name]=g@unit(z[used].sum(0)) if used.any() else np.full(len(g),np.nan)
    if ok.any():
        z=z[ok]
        a=rows[ok,-9:]
        result["quality"]=g@unit((z*a[:,:1]).sum(0))
        result["norm"]=g@unit((z*a[:,6:7]**2).sum(0))
        result["last_seen"]=g@z[-1]
        result["ema"]=g@unit((z*.75**np.arange(len(z)-1,-1,-1)[:,None]).sum(0))
        # Symmetric set coverage, normalized for the number of usable references.
        similarity=np.where(valid[:,:,None],views@z.T,-np.inf)
        result["set"]=.5*(similarity.max(1).mean(1)+
            np.where(valid,similarity.max(2),0).sum(1)/valid.sum(1).clip(min=1))
        result["multiple"]=similarity.max(1).mean(1)
        result["best_quality"]=g@z[np.argmax(a[:,0])]
    else:
        for name in ("quality","norm","last_seen","ema","set","multiple","best_quality"):
            result[name]=result["uniform"].copy()
    return {k:np.where(valid.any(1),v,np.nan) for k,v in result.items()}
