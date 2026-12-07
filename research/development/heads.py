"""Fit train-only probes; calibrate on one validation half and evaluate on the other."""
import argparse
import csv
import json
import sys
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from features import CACHE, EMBEDDERS, RESULT, read_rows


SEED=314159
HEADS=('logistic','xgboost','mlp')

def fit_probe(kind,x,y,path):
    if kind=='xgboost':
        subprocess.run([sys.executable,str(Path(__file__).with_name('xgb_worker.py')),path.name.removesuffix('-xgboost')],check=True)
        return
    scaler=StandardScaler().fit(x)
    x=scaler.transform(x)
    weights=dict(mean=scaler.mean_.astype('float32'),scale=scaler.scale_.astype('float32'))
    if kind=='logistic':
        probe=LogisticRegression(C=1,max_iter=600,random_state=SEED).fit(x,y)
        weights.update(w=probe.coef_[0].astype('float32'),b=probe.intercept_.astype('float32'))
    else:
        torch.manual_seed(SEED)
        layers=torch.nn.Sequential(torch.nn.Linear(x.shape[1],128),torch.nn.GELU(),torch.nn.Dropout(.1),torch.nn.Linear(128,1))
        opt=torch.optim.AdamW(layers.parameters(),lr=.001,weight_decay=.01)
        data=torch.from_numpy(x)
        labels=torch.from_numpy(y.astype('float32'))
        for _ in range(12):
            for ids in torch.randperm(len(x)).split(512):
                opt.zero_grad()
                logits=layers(data[ids]).flatten()
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,labels[ids])
                loss.backward()
                opt.step()
        weights.update({f'p{i}':p.detach().numpy() for i,p in enumerate(layers.parameters())})
    np.savez(path.with_suffix('.npz'),**weights)

def load_probe(kind,path):
    if kind=='pretrained':return lambda x:x[:,0]
    if kind=='xgboost':
        learner=json.loads(path.with_suffix('.json').read_text())['learner']
        assert learner['objective']['name']=='binary:logistic'
        base=float(learner['learner_model_param']['base_score'])
        bias=np.float32(np.log(base/(1-base)))
        trees=learner['gradient_booster']['model']['trees']
        def score(x):
            out=np.full(len(x),bias,dtype=np.float32)
            for tree in trees:
                ids=tree['split_indices']; cut=tree['split_conditions']
                left=tree['left_children']; right=tree['right_children']
                if len(x)==1:
                    node=0
                    while left[node]>=0:
                        node=left[node] if float(x[0,ids[node]])<float(np.float32(cut[node])) else right[node]
                    out[0]+=np.float32(cut[node])
                else:
                    nodes=np.zeros(len(x),dtype=int)
                    idx=np.arange(len(x))
                    ll,rr,ff,cc=map(np.asarray,(left,right,ids,cut))
                    cc=cc.astype('float32')
                    while np.any(ll[nodes]>=0):
                        active=ll[nodes]>=0
                        old=nodes[active]
                        nodes[active]=np.where(x[idx[active],ff[old]]<cc[old],ll[old],rr[old])
                    out+=cc[nodes]
            return out
        return score
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as f: w=dict(f)
    def predict(x):
        z=(x-w['mean'])/w['scale']
        if kind=='logistic':return z@w['w']+w['b'][0]
        from scipy.special import ndtr
        h=z@w['p0'].T+w['p1']
        return ((h*ndtr(h))@w['p2'].T+w['p3']).reshape(-1)
    return predict

def expected_calibration_error(y,p):
    bins=np.minimum((p*10).astype(int),9)
    return sum(np.mean(bins==i)*abs(p[bins==i].mean()-y[bins==i].mean()) for i in np.unique(bins))

def threshold(real_logits,alpha):
    # At most floor(alpha*N) false positives, including tied scores.
    a=np.sort(real_logits.astype('float64'))[::-1]
    return float(np.nextafter(a[int(len(a)*alpha)],np.inf))

def evaluate(y,z,cal):
    p=expit(cal['slope']*z+cal['intercept'])
    raw=expit(z)
    record=dict(n=len(y),positives=int(y.sum()),auc=roc_auc_score(y,z),f1=f1_score(y,p>=.5),
                brier=brier_score_loss(y,p),ece=expected_calibration_error(y,p),
                raw_brier=brier_score_loss(y,raw),raw_ece=expected_calibration_error(y,raw),raw_f1=f1_score(y,raw>=.5))
    for key in ('01','05'):
        # Explicit float64 keeps the strict tie handling of nextafter.
        tn,fp,fn,tp=map(int,confusion_matrix(y,z.astype('float64')>=cal['threshold_'+key],labels=[0,1]).ravel())
        record.update({f'fpr_{key}':fp/(fp+tn),f'fnr_{key}':fn/(fn+tp),f'matrix_{key}':[[tn,fp],[fn,tp]]})
    return record

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('alias')
    parser.add_argument('view')
    args=parser.parse_args()
    stem=f'{args.alias}-{args.view}'
    rows=read_rows(args.alias)
    X=np.load(CACHE/(stem+'.npy'),mmap_mode='r')
    assert (RESULT/(stem+'-run.json')).is_file() and len(rows)==len(X)
    ok=np.isfinite(X[:,0])
    role=np.array([r['role'] for r in rows])
    y=np.array([int(r['label']) for r in rows])
    train=(role=='train')&ok
    calib=(role=='calibration')&ok
    compare=(role=='comparison')&ok
    valids=np.flatnonzero(role!='train')
    output=RESULT/'candidates'
    output.mkdir(exist_ok=True)
    modeldir=CACHE/'heads'
    modeldir.mkdir(exist_ok=True)
    for kind in HEADS if args.alias in EMBEDDERS else ('pretrained',):
        name=stem+'-'+kind
        path=modeldir/name
        start=time.perf_counter()
        if kind!='pretrained':fit_probe(kind,X[train],y[train],path)
        raw=np.full(len(y),np.nan,dtype=np.float64)
        vs=ok&(role!='train')
        raw[vs]=load_probe(kind,path)(X[vs])
        if kind=='xgboost':
            np.testing.assert_allclose(raw[vs],np.load(path.with_suffix('.reference.npy')),rtol=1e-5,atol=1e-5)
        platt=LogisticRegression(C=1e5,max_iter=500).fit(raw[calib,None],y[calib])
        slope=float(platt.coef_[0,0])
        intercept=float(platt.intercept_[0])
        if slope<0:
            slope=0.
            intercept=float(np.log(y[calib].mean()/(1-y[calib].mean())))
        optional=lambda a:threshold(raw[calib&(y==0)],a)
        calibration=dict(slope=slope,intercept=intercept,threshold_01=optional(.01),threshold_05=optional(.05))
        metrics=evaluate(y[compare],raw[compare],calibration)
        failed_real=int(((role=='comparison') & ~ok & (y==0)).sum())
        failed_fake=int(((role=='comparison') & ~ok & (y==1)).sum())
        (tn,fp),(fn,tp)=metrics['matrix_01']
        metrics.update(unscored_real=failed_real,unscored_fake=failed_fake,
                       operational_fpr_01=(fp+failed_real)/(tn+fp+failed_real),
                       operational_fnr_01=fn/(fn+tp+failed_fake))
        record=dict(candidate=name,alias=args.alias,view=args.view,head=kind,
                    train_n=int(train.sum()) if kind!='pretrained' else 0,calibration_n=int(calib.sum()),
                    calibration=calibration,comparison=metrics,head_fit_and_score_seconds=time.perf_counter()-start)
        (output/(name+'.json')).write_text(json.dumps(record,indent=2)+'\n')
        with (output/(name+'.csv')).open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['path','role','label','raw_logit','calibrated_fake_probability'])
            for i in valids:
                w.writerow([rows[i]['path'],role[i],y[i],raw[i] if ok[i] else '',
                            expit(slope*raw[i]+intercept) if ok[i] else ''])
        print(name,metrics,flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(limits=4): main()
