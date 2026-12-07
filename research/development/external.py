"""One external evaluation for the locked candidate and prespecified whole-image baseline."""
import csv
import hashlib
import io
import json
from collections import defaultdict,Counter
from zipfile import ZipFile
from pathlib import PurePosixPath

from features import CACHE,ROOT,RESULT,load_model
from heads import load_probe,evaluate
from latency import score_bytes
from inventory import fingerprint
from lock_candidate import digest
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN
import torch

def blocks(ph):
    return [(s,(ph>>s)&((1<<n)-1)) for s,n in [(0,13),(13,13),(26,13),(39,13),(52,12)]]

def external_manifest(z):
    buckets=defaultdict(set)
    with (RESULT/'inventory.csv').open() as f:
        for r in csv.DictReader(f):
            h=int(r['phash'],16)
            for k in blocks(h):buckets[k].add(h)
    meta=json.loads(z.read('provenance.json'))
    expected_counts = {'real': 1000, 'adm': 500, 'sd21': 500}
    assert Counter(r['group'] for r in meta) == expected_counts
    entries = [name for name in z.namelist() if name != 'provenance.json']
    assert len(entries) == len(set(entries)) == sum(expected_counts.values())
    remaining = Counter((r['group'], r['image_sha256']) for r in meta)
    rows=[]
    previous=defaultdict(list)
    groups=[]
    def root(i):
        while groups[i]!=i:
            groups[i]=groups[groups[i]]
            i=groups[i]
        return i
    for path in sorted(entries):
        data=z.read(path)
        sha=hashlib.sha256(data).hexdigest()
        label, filename = PurePosixPath(path).parts
        assert label in expected_counts and PurePosixPath(filename).stem.isdigit()
        assert remaining[label, sha] > 0
        remaining[label, sha] -= 1
        ph=fingerprint(data)
        keys=blocks(ph)
        overlap=any((ph^other).bit_count()<=4 for k in keys for other in buckets[k])
        i=len(rows)
        groups.append(i)
        for k in keys:
            for j,h in previous[k]:
                if (ph^h).bit_count()<=4:groups[root(j)]=root(i)
            previous[k].append((i,ph))
        rows.append(dict(path=path,source=label,label=int(label!='real'),sha256=sha,phash=f'{ph:016x}',overlap=overlap))
    assert not any(remaining.values())
    components=defaultdict(list)
    for i in range(len(rows)):components[root(i)].append(i)
    for cc in components.values():
        remove=any(rows[i]['overlap'] for i in cc) or len({rows[i]['label'] for i in cc})>1
        for i in cc:rows[i]['eligible']=not remove and i==min(cc)
    return rows

def main():
    torch.set_num_threads(4)
    lock=json.loads((RESULT/'locked.json').read_text())
    for name,sha in lock['files'].items():assert digest(ROOT/name)==sha
    infos=[lock['config'],json.loads((RESULT/'candidates/baseline-whole-pretrained.json').read_text())]
    transfer = json.loads((RESULT/'external-sources.json').read_text())
    assert digest(CACHE/'external.zip') == transfer['guest_and_host_sha256']
    report={}
    with ZipFile(CACHE/'external.zip') as z:
        rows=external_manifest(z)
        with (RESULT/'external-inventory.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
        for info in infos:
            alias=info['alias']
            model,cfg,spec=load_model(alias,'mps')
            loc=MTCNN(image_size=160,margin=12)
            probe=load_probe(info['head'],CACHE/'heads'/info['candidate'])
            scores=[]
            for r in rows:
                if not r['eligible']:continue
                out=score_bytes(z.read(r['path']),alias,info['view'],model,cfg,spec,'mps',loc,probe,info['calibration'])
                scores.append(dict(path=r['path'],label=r['label'],source=r['source'],logit=out[0] if out else '',probability=out[1] if out else ''))
            with (RESULT/('external-'+info['candidate']+'.csv')).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(scores[0]));w.writeheader();w.writerows(scores)
            valid=[r for r in scores if r['logit']!='']
            m=evaluate(np.array([r['label'] for r in valid]),np.array([r['logit'] for r in valid]),info['calibration'])
            m['attempts']=len(scores)
            m['by_source']={}
            for source in ('real','adm','sd21'):
                sub=[r for r in scores if r['source']==source]
                m['by_source'][source]=dict(n=len(sub),unscored=sum(r['logit']=='' for r in sub),
                    rejected=sum(r['logit']=='' or r['logit']>=info['calibration']['threshold_01'] for r in sub))
            report[info['candidate']]=m
    (RESULT/'external-metrics.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
