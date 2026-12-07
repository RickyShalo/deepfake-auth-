"""Batch-one latency of the complete local candidate, including decoding and localization."""
import argparse
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK","1")
import csv
import io
import json
import resource
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.special import expit
import torch
from facenet_pytorch import MTCNN
from threadpoolctl import threadpool_limits

from features import CACHE, RESULT, load_model, transform, infer, image_view
from heads import load_probe

def score_bytes(data, alias, view, model, cfg, spec, device, locator, probe, calibration):
    with Image.open(io.BytesIO(data)) as raw: im=raw.convert('RGB')
    if view!='whole':
        boxes,probs=locator.detect(im)
        kept=[] if boxes is None else boxes[probs>=.95]
        if len(kept)!=1:return None
        im=image_view(im,view,kept[0])
    x=transform(im,spec)[None].to(device)
    vec=infer(model,alias,x,cfg).float().cpu().numpy()
    z=float(probe(vec)[0])
    p=float(expit(calibration['slope']*z+calibration['intercept']))
    return z,p,z>=calibration['threshold_01']

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('alias')
    parser.add_argument('--device',default='mps')
    args=parser.parse_args()
    device=args.device
    torch.set_num_threads(4)
    model,cfg,spec=load_model(args.alias,device)
    loc=MTCNN(image_size=160,margin=12)
    with (RESULT/'inventory.csv').open() as f: rows=[r for r in csv.DictReader(f) if r['role']=='calibration']
    per_label=[sorted((r for r in rows if r['label']==l),key=lambda r:r['sha256']) for l in ('0','1')]
    sample=[r for pair in zip(per_label[0][:36],per_label[1][:36]) for r in pair]
    with ZipFile(CACHE/'official.zip') as archive:inputs=[archive.read(r['path']) for r in sample]
    for jf in sorted((RESULT/'candidates').glob(args.alias+'-*.json')):
        info=json.loads(jf.read_text())
        probe=load_probe(info['head'],CACHE/'heads'/info['candidate'])
        times=[]
        with jf.with_suffix('.csv').open() as f:
            saved={r['path']:r['raw_logit'] for r in csv.DictReader(f) if r['role']=='calibration'}
        differences=[]
        decision_changes=0
        coverage_changes=0
        for i,img in enumerate(inputs):
            start=time.perf_counter()
            obs=score_bytes(img,args.alias,info['view'],model,cfg,spec,device,loc,probe,info['calibration'])
            if i>=8:times.append((time.perf_counter()-start)*1000)
            previous=saved[sample[i]['path']]
            coverage_changes+=int(bool(previous)!=(obs is not None))
            if obs is not None and previous:
                old=float(previous)
                differences.append(abs(obs[0]-old))
                decision_changes+=int(obs[2]!=(old>=info['calibration']['threshold_01']))
        info['profile_'+device]=dict(n=len(times),warmup=8,parity_n=len(inputs),coverage_changes=coverage_changes,decision_changes=decision_changes,
                max_abs_logit_delta=max(differences,default=None),median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2),
                mps_driver_mib=torch.mps.driver_allocated_memory()/(1024**2) if device=='mps' else None)
        jf.write_text(json.dumps(info,indent=2)+'\n')
        print(info['candidate'],info['profile_'+device],flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
