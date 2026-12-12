"""Describe native support before interpreting any scores."""
import json
from pathlib import Path
import numpy as np
from .sense import ROOT, NAMES, EDGES


def summary(meta):
    ok=meta[np.isfinite(meta[...,0])]
    report=dict(scheduled=int(np.prod(meta.shape[:-1])),usable=len(ok))
    if not len(ok):
        return report
    width=ok[:,0]
    def quant(x):
        finite=x[np.isfinite(x)]
        return [len(finite),*np.round(np.percentile(finite,[5,50,95]),4).tolist()] if len(finite) else [0]
    report.update(metrics={k:quant(a) for k,a in zip(NAMES,ok.T)},
                  width_bins=np.bincount(np.digitize(width,EDGES),minlength=6).tolist(),
                  narrower112=int((width<112).sum()),
                  aligned_reduction={n:int((ok[:,3]*n/112<1).sum()) for n in (112,160,224,384,512)})
    return report


def describe(root,name):
    stages=json.loads((root/(name+".json")).read_text())
    with np.load(root/(name+".npz")) as bundle:
        meta=bundle["meta"]
        nr=bundle["ref"].shape[1]
    return dict(**stages,gallery=summary(meta[:,:nr]),probe=summary(meta[:,nr:]))


if __name__=="__main__":
    import sys
    print(json.dumps({name:describe(ROOT,name) for name in sys.argv[1:] or ("walk",)},indent=2,allow_nan=False))
