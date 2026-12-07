"""Check that the research whole/tight views reproduce the local app's CPU scores."""
import csv
import io
import json
import os
import sys
from zipfile import ZipFile
from PIL import Image
import numpy as np
from scipy.special import expit

from inventory import ROOT,CACHE,RESULT
os.environ['HF_HUB_OFFLINE']=os.environ['TRANSFORMERS_OFFLINE']='1'
sys.path.insert(0,str(ROOT))
import face_utils
import torch

def main():
    torch.set_num_threads(4)
    folder=RESULT/'candidates'
    results={}
    with ZipFile(CACHE/'official.zip') as z:
        for view in ('whole','tight'):
            with (folder/f'baseline-{view}-pretrained.csv').open() as f:
                rows=[r for r in csv.DictReader(f) if r['role']=='calibration']
            selected=[r for label in ('0','1') for r in sorted((r for r in rows if r['label']==label),key=lambda r:r['path'])[:64]]
            delta=[]; changed=0; coverage=0
            for r in selected:
                im=Image.open(io.BytesIO(z.read(r['path']))).convert('RGB')
                if view=='tight':
                    try:_,im,_=face_utils.analyze_face(im)
                    except ValueError:
                        coverage+=bool(r['raw_logit']);continue
                if not r['raw_logit']:
                    coverage+=1;continue
                official=face_utils.get_fake_score(im)
                observed=expit(float(r['raw_logit']))
                delta.append(abs(official-observed))
                changed+=int((official>=.5)!=(observed>=.5))
            results[view]=dict(attempts=len(selected),scores=len(delta),mean_abs_delta=float(np.mean(delta)),
                               max_abs_delta=max(delta),threshold_changes=changed,coverage_changes=int(coverage))
    (RESULT/'baseline-parity.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results)

if __name__=='__main__':main()
