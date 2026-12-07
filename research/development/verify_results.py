"""Independently check split exclusivity, saved predictions and operating-point counts."""
import csv
import hashlib
import json
from collections import Counter,defaultdict
from zipfile import ZipFile
import numpy as np
from sklearn.metrics import confusion_matrix,roc_auc_score
from inventory import ROOT,RESULT,CACHE

def main():
    reference=json.loads((RESULT/'baseline-files.json').read_text())
    with ZipFile(CACHE/'baseline.zip') as snapshot:
        for name,digest in reference.items():
            assert hashlib.sha256(snapshot.read(name)).hexdigest()==digest
            if not name.startswith('docs/') and name!='README.md':
                assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    with (RESULT/'inventory.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==140000 and len({r['path'] for r in rows})==140000
    roles={'train','calibration','comparison','test'}
    kept=[r for r in rows if r['role'] in roles]
    assert len({r['group'] for r in kept})==len(kept)
    assert len({r['sha256'] for r in kept})==len(kept)
    valid={r['path']:r for r in kept if r['split']=='valid'}
    verified=[]
    for file in sorted((RESULT/'candidates').glob('*.json')):
        cfg=json.loads(file.read_text()); m=cfg['comparison'];cal=cfg['calibration']
        with file.with_suffix('.csv').open() as f:pred=list(csv.DictReader(f))
        assert len(pred)==len(valid) and {r['path'] for r in pred}==valid.keys()
        for r in pred:assert (r['role'],r['label'])==(valid[r['path']]['role'],valid[r['path']]['label'])
        comp=[r for r in pred if r['role']=='comparison' and r['raw_logit']]
        y=np.array([int(r['label']) for r in comp])
        z=np.array([float(r['raw_logit']) for r in comp])
        assert abs(roc_auc_score(y,z)-m['auc'])<1e-12
        for key in ('01','05'):
            threshold=cal['threshold_'+key]
            cm=confusion_matrix(y,z>=threshold,labels=[0,1]).tolist()
            assert cm==m['matrix_'+key]
            real=[r for r in pred if r['role']=='calibration' and r['label']=='0' and r['raw_logit']]
            assert sum(float(r['raw_logit'])>=threshold for r in real)<=len(real)*int(key)/100
        verified.append(file.stem)
    assert len(verified)>=21
    print(f'Passed: baseline snapshot, distinct component assignment, {len(valid)} unique validation inputs, {len(verified)} candidate files, independently recalculated ROC-AUC and threshold matrices.')

if __name__=='__main__':main()
