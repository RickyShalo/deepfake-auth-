"""Training-only participant validation and selection of training duration."""
import json
import os
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from .panels import load,features,baselines,legacy
from .learn import SEEDS,MODES,fit,predict


def diagnostic(s,y):
    valid=np.isfinite(s)
    neg=np.sort(s[valid&~y])[::-1]
    c=float(np.nextafter(float(neg[len(neg)//100]),np.inf))
    return dict(n=int(valid.sum()),owners=int((valid&y).sum()),hits=int((y&(s.astype(float)>=c)).sum()),
                flags=int((~y&(s.astype(float)>=c)).sum()),cut=c,auc=float(roc_auc_score(y[valid],s[valid])))


def train(root,device,save=True):
    torch.set_num_threads(2)
    os.umask(0o077)
    panel=load(root,"train")
    g,o,_,z=panel
    y=o[:,None]==np.arange(len(g))
    report={"pilot":{k:diagnostic(s,y) for k,s in baselines(panel).items() if k!="current"}}
    valid=np.isfinite(z[...,0])
    report.update(walks=int(len(o)),two_or_more=int((valid.sum(1)>=2).sum()),
                  neighboring=int((valid.reshape(-1,4)[:,1:]&valid.reshape(-1,4)[:,:-1]).sum()))
    score=z[:,:,:128]@np.asarray([np.mean(g[i,:,:128],0)/np.linalg.norm(np.mean(g[i,:,:128],0)) for i in o])[:,:,None]
    report["takes_best_frame_at_mean_cut"]=int((score>report["pilot"]["uniform"]["cut"]).any(1).sum())
    # First nine identities train. Last four people and their galleries withheld from both classes.
    a=(o[:,None]<9)&(np.arange(len(g))<9)
    b=(o[:,None]>=9)&(np.arange(len(g))>=9)
    report["fit"]={}
    for mode in MODES:
        x,label=features(panel,"loop" if mode=="loop" else "open")
        result={}
        for epochs in (25,75):
            curves=[]
            for seed in SEEDS:
                model,curve=fit(x[a.ravel()],label[a.ravel()],mode,seed,epochs,device)
                p=predict([model],x[b.ravel()])[0]
                t=label[b.ravel()]
                loss=np.logaddexp(0,np.where(t,-p,p))
                curves.append(dict(train=curve,val=float((np.nanmean(loss[t])+np.nanmean(loss[~t]))/2),
                                   spread=float(np.nanstd(p))))
            result[epochs]=curves
        choice=min(result,key=lambda k:np.mean([e["val"] for e in result[k]]))
        start=perf_counter()
        nets=[]
        for seed in SEEDS:
            net,_=fit(x,label,mode,seed,choice,device)
            nets.append(net)
            if save:
                torch.save(net.state_dict(),root/f"{mode}-{seed}.pt")
        report["fit"][mode]=dict(validation=result,epochs=choice,total_seconds=perf_counter()-start,
                                 training=[diagnostic(s,label) for s in predict(nets,x)])
    return report


if __name__=="__main__":
    print(json.dumps(train(Path(sys.argv[1]),sys.argv[2]),indent=2))
