"""Fixed post-lock image-processing diagnostics on comparison data, with locked thresholds."""
import csv
import io
import json
from collections import defaultdict
from zipfile import ZipFile

import numpy as np
from PIL import Image
from latency import score_bytes
from features import CACHE,RESULT,load_model
from heads import load_probe,evaluate
from facenet_pytorch import MTCNN
import torch

def transformed(data,condition):
    if condition=='original':return data
    img=Image.open(io.BytesIO(data)).convert('RGB')
    out=io.BytesIO()
    if condition=='resize128':
        img.resize((128,128),Image.Resampling.BICUBIC).resize(img.size,Image.Resampling.BICUBIC).save(out,'PNG')
    else:img.save(out,'JPEG',quality=int(condition[4:]))
    return out.getvalue()

def main():
    torch.set_num_threads(4)
    cfg=json.loads((RESULT/'locked.json').read_text())['config']
    model,config,spec=load_model(cfg['alias'],'mps')
    probe=load_probe(cfg['head'],CACHE/'heads'/cfg['candidate'])
    loc=MTCNN(image_size=160,margin=12)
    with (RESULT/'inventory.csv').open() as f:rows=[r for r in csv.DictReader(f) if r['role']=='comparison']
    selected=[r for label in ('0','1') for r in sorted((x for x in rows if x['label']==label),key=lambda x:x['sha256'])[:500]]
    scored=defaultdict(list)
    with ZipFile(CACHE/'official.zip') as z,(RESULT/'processing-stress.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['path','label','condition','raw_logit'])
        for r in selected:
            data=z.read(r['path'])
            for c in ('original','jpeg95','jpeg80','resize128'):
                out=score_bytes(transformed(data,c),cfg['alias'],cfg['view'],model,config,spec,'mps',loc,probe,cfg['calibration'])
                w.writerow([r['path'],r['label'],c,'' if out is None else out[0]])
                if out is not None:scored[c].append((int(r['label']),out[0]))
    result={}
    for c,values in scored.items():
        y,z=zip(*values)
        result[c]=evaluate(np.array(y),np.array(z),cfg['calibration'])
        result[c]['attempts']=len(selected)
    (RESULT/'processing-stress.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
