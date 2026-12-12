"""Exploratory development replay at a fixed, separate calibration threshold."""
from pathlib import Path
from time import perf_counter
import json
import os
import resource
import sys

import numpy as np
import torch

from research.phase6.study import calibrate, counts, paired
from .model import net_for, read, SEEDS
from .train import MODES, REFITS, DROPS, publish
from .batch import load, subset, panel


def load_fits(root, stage):
    models = {}
    for name in (*MODES, *(REFITS if stage=="final" else ())):
        nets = []
        for seed in SEEDS:
            net = net_for(name)
            path = root/f"{stage}-{name}-{seed}.pt"
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            nets.append(net.eval())
        models[name if name in MODES else "refit_"+name] = nets
    return models


def truth(p):
    return np.repeat(np.arange(p["n"]), p["b"])


def score(fits,p):
    x,c = p["data"][:2]
    values = dict(p["controls"])
    for name in (*fits, *DROPS):
        models = fits.get(name,fits["integrated"])
        mode = name.removeprefix("refit_")
        values[name] = read(models,mode,x,c).reshape(-1,p["n"])
    if p["style"]!="walk":
        for s in values.values():
            s[~p["usable"]] = np.nan
    return values


def cuts(cal,owners):
    return {k:calibrate(v,owners) for k,v in cal.items()}


def summary(p, scores, cut):
    o = truth(p)
    y = o[:,None]==np.arange(p["n"])
    previous = (o[:,None]-1)%p["n"]==np.arange(p["n"])
    r = {}
    for k,s in scores.items():
        if p["style"]=="absent":
            r[k] = dict(current_scored=int(np.isfinite(s).sum()),accepted=int((s>=cut[k]).sum()))
            continue
        rec = counts(s,o,cut[k])
        hits = s>=cut[k]
        if p["style"]=="change":
            rec["stale"] = int(hits[previous].sum())
            rec["unrelated"] = int(hits[~(y|previous)].sum())
            rec["fresh_only"] = int((hits[y] & ~hits[previous]).sum())
            rec["stale_scored"] = int(np.isfinite(s[previous]).sum())
        rec["candidate_vs_control"] = paired(scores["integrated"],s,o,cut["integrated"],cut[k])
        r[k] = rec
    return r


@torch.no_grad()
def track(fits,p,cut):
    """Compare accumulated measured prefix hits and current identity transitions."""
    x,c = p["data"][:2]
    n, b = p["n"],p["b"]
    o = truth(p)
    old = (o-1)%n if p["style"]=="change" else o
    both = (o[:,None]==np.arange(n)) | (old[:,None]==np.arange(n))
    history = np.zeros_like(both)
    stale, fresh, unrelated, supported, reset, attention, retained = [],[],[],[],[],[],[]
    revisions = np.full(len(o),-1)
    gate = np.mean([torch.sigmoid(m(x)[1]).numpy() for m in fits["integrated"]],0)
    gate = gate.reshape(-1,n,x.shape[1])[:,0,:]
    for j in range(x.shape[1]):
        v = read(fits["integrated"],"integrated",x[:,:j+1],c[:,:j+1]).reshape(-1,n)
        now = x[:,j,4].reshape(-1,n).numpy()>0
        hits = (v>=cut["integrated"])&now
        history |= hits
        index = np.arange(len(o))
        if j==7:
            before = int(history[index,old].sum())
        recent = hits[index,o]
        older = hits[index,old]
        if j>=11:
            correct = recent & (~older if p["style"]=="change" else True)
            revisions[(revisions<0)&correct] = j-10
        known = x[:,j,41].reshape(-1,n).numpy()[:,0]>0
        reset.append(int(((gate[:,j]<.5)&known).sum()))
        stale.append(int(older.sum()))
        fresh.append(int(recent.sum()))
        unrelated.append(int(hits[~both].sum()))
        supported.append(int(now[:,0].sum()))
        retained.append(float(np.mean(gate[known,j])) if known.any() else None)
        current_weights = np.mean([m(x[:,:j+1])[2][:,-1].numpy() for m in fits["integrated"]],0)
        attention.append(float(current_weights.mean()))
    if p["style"]=="absent":
        both = old[:,None]==np.arange(n)
    return dict(prior_identified=before,clip_hits=int(history[both].sum()),clip_people=int(both.sum()),
                clip_other=int(history[~both].sum()),clip_wrong=int((~both).sum()),
                reached_in_slots={str(i):int((revisions==i).sum()) for i in np.unique(revisions)},
                old=stale,new=fresh,unrelated=unrelated,usable=supported,
                mean_retention=retained,current_weight=attention,reset=reset,
                fixed_reset=np.bincount(np.concatenate(p["fixed"]),minlength=x.shape[1]).tolist())


def forecast(p):
    """Previous-view geometry and descriptor baselines for non-interrupted visits."""
    from .model import Forecast
    result = {}
    for group,coef,name in p:
        state = Forecast(coef)
        errs = []
        for sequence in group["x"].reshape(-1,*group["x"].shape[-2:]):
            for t,row in enumerate(sequence):
                if t%group["period"]==0:
                    state = Forecast(coef)
                pred = state.predict()
                if pred is not None and np.isfinite(row[0]) and state.gap==0:
                    for z,xy,_ in (pred, state.last):
                        errs.append([np.linalg.norm(row[-7:-5]-xy),1.-z@row[:128]])
                state.update(pred,row,np.zeros((12,128)))
        a = np.asarray(errs).reshape(-1,2,2)
        result[name] = dict(pairs=len(a),forecast_then_persistence_xy_cos=a.mean(0).tolist())
    return result


def compare(asset,root):
    t = perf_counter()
    train = json.loads((root/"training.json").read_text())
    groups = load(asset)
    walk = subset(groups,[slice(9,13)]*2)[0]
    cal = subset(groups,[slice(13,17)]*2)[1]
    replay = subset(groups,[slice(17,21)]*2)[1]
    coef = train["final_coef"]
    nets = load_fits(root,"final")
    original = panel(cal,coef,"same",4,True)
    calibration = score(nets,original)
    thresholds = cuts(calibration,truth(original))
    publish(root,"config",dict(coefficient=coef,threshold=thresholds["integrated"]))
    np.savez(root/"cal.npz",**calibration)
    result = dict(cutoffs=thresholds, calibration=summary(original,calibration,thresholds),episodes={},tracks={})
    settings = [(s,k) for s in ("same","change") for k in (1,4,15)]
    settings += [(s,4) for s in ("absent","ordinary","blank_history","repeat","shuffle","one_bad","reverse")]
    for style,length in settings:
        p = panel(replay,coef,style,length,True)
        name = style+str(length)
        values = score(nets,p)
        np.savez(root/f"{name}.npz",**values)
        result["episodes"][name] = summary(p,values,thresholds)
        if style in ("same","change","absent") and length in (4,15):
            result["tracks"][name] = track(nets,p,thresholds)
    result["forecast"] = forecast([(walk,train["coef"],"walk"),(replay,coef,"visit")])
    first = load_fits(root,"validation")
    ca = panel(cal,train["coef"],"same",4,True)
    c = cuts(score(first,ca),truth(ca))
    w = panel(walk,train["coef"],"walk",controls=True)
    v = score(first,w)
    np.savez(root/"walk.npz",**v)
    result["validation_walk"] = dict(cutoffs=c, results=summary(w,v,c))
    result["timing"] = dict(seconds=perf_counter()-t,
                            peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    publish(root,"study",result)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(2)
    compare(Path(sys.argv[1]),Path(sys.argv[2]))
