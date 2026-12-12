"""Post hoc checks on initialization and completely withholding a source from fit."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from research.phase6.study import calibrate, counts
from .model import Observer, read, motion_fit, SEEDS
from .study import truth, load_fits
from .batch import load, combine, panel, subset
from .train import fit, publish


def measure(models,p,cut=None):
    x,c = p["data"][:2]
    s = read(models,"integrated",x,c).reshape(-1,4)
    o = truth(p)
    if cut is None:
        return calibrate(s,o)
    out = counts(s,o,cut)
    if p["style"]=="change":
        out["stale"] = int((s[np.arange(len(o)),(o-1)%4]>=cut).sum())
    if p["style"] in ("change","same"):
        with torch.no_grad():
            probs = np.mean([torch.sigmoid(net(x)[1][:,11]).numpy() for net in models],0)
        signal = probs.reshape(-1,4)[:,0]
        out.update(reset=int((signal<.5).sum()),mean_carry=float(signal.mean()))
    return out


def diagnose(groups,root):
    cfg = json.loads((root/"config.json").read_text())
    coef = cfg["coefficient"]
    # Keep the trained reliability and score projection and change only the
    # boundary parameters back to their initialization for the matching seed.
    original = load_fits(root,"final")["integrated"]
    for model,seed in zip(original,SEEDS):
        torch.manual_seed(seed)
        model.boundary.load_state_dict(Observer().boundary.state_dict())
    result = {}
    for label,models,source in (("initial_gate",original,None),("walk_fit",None,0),("visit_fit",None,1)):
        if source is not None:
            train = [subset(groups,[slice(9)]*2)[source]]
            coef = motion_fit(train)
            data = combine(train,coef)
            models = [fit(data,"integrated",s,40)[0] for s in SEEDS]
        cal = panel(subset(groups,[slice(13,17)]*2)[1],coef,"same",4)
        cut = cfg["threshold"] if source is None else measure(models,cal)
        r = dict(cut=cut)
        if source!=0 and source is not None:
            r["walk"] = measure(models,panel(subset(groups,[slice(9,13)]*2)[0],coef,"walk"),cut)
        if source!=1:
            visit = subset(groups,[slice(17,21)]*2)[1]
            for style in ("same","change"):
                r[style] = measure(models,panel(visit,coef,style,4),cut)
        result[label] = r
    return result


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(2)
    root = Path(sys.argv[2])
    publish(root,"control",diagnose(load(Path(sys.argv[1])),root))
