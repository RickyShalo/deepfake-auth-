"""Audit the official archive for cross-split duplicates before any fitting."""
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / '.runtime/development'
RESULT = ROOT / 'results/development'
ARCHIVE_SHA = 'ddaec55d781628e9f356543aa05c4946c3e6670b9232998b538579332ce6929f'

def fingerprint(data):
    with Image.open(io.BytesIO(data)) as im:
        thumb = np.asarray(im.convert('L').resize((32,32),Image.Resampling.LANCZOS),dtype=float)
    low = dctn(thumb,type=2)[:8,:8]
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(),'big')

def main():
    path=CACHE/'official.zip'
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==ARCHIVE_SHA
    rows=[]
    buckets=defaultdict(list)
    hashes=[]
    parents=[]
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i
    counts=Counter()
    with ZipFile(path) as archive, (RESULT/'duplicate-pairs.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['a','b','same_bytes','phash_distance'])
        for name in sorted(archive.namelist()):
            parts=Path(name).parts
            if len(parts)<3 or parts[-3] not in ('train','valid','test') or parts[-2] not in ('real','fake') or not name.endswith('.jpg'):continue
            data=archive.read(name)
            digest=hashlib.sha256(data).hexdigest()
            ph=fingerprint(data)
            i=len(rows)
            parents.append(i)
            # Five disjoint bit blocks guarantee a shared block for distance <= 4.
            keys=[(shift,(ph>>shift)&((1<<width)-1)) for shift,width in [(0,13),(13,13),(26,13),(39,13),(52,12)]]
            candidates=set()
            for key in keys:
                candidates.update(buckets[key])
                buckets[key].append(i)
            for j in candidates:
                d=(ph^hashes[j]).bit_count()
                if d<=4:
                    parents[root(j)]=root(i)
                    writer.writerow([rows[j]['path'],name,rows[j]['sha256']==digest,d])
                    counts[' / '.join(sorted((parts[-3],rows[j]['split'])))]+=1
            rows.append(dict(path=name,split=parts[-3],label=int(parts[-2]=='fake'),sha256=digest,phash=f'{ph:016x}'))
            hashes.append(ph)
    assert Counter((r['split'],r['label']) for r in rows)=={(s,l):n for s,n in [('train',50000),('valid',10000),('test',10000)] for l in (0,1)}
    groups=defaultdict(list)
    for i in range(len(rows)):groups[root(i)].append(i)
    for members in groups.values():
        rep=min(members,key=lambda i:(['test','valid','train'].index(rows[i]['split']),rows[i]['path']))
        conflict=len({rows[i]['label'] for i in members})>1
        for i in members:
            rows[i]['group']=rep
            rows[i]['role']='exclude' if conflict or i!=rep else rows[i]['split']
    for label in (0,1):
        valid=sorted((r for r in rows if r['role']=='valid' and r['label']==label),key=lambda r:r['sha256'])
        for i,r in enumerate(valid): r['role']='calibration' if i%2==0 else 'comparison'
    with (RESULT/'inventory.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary=dict(rows=len(rows),distinct_bytes=len({r['sha256'] for r in rows}),pairs=dict(counts),
                 roles=dict(Counter(r['role'] for r in rows)),groups=len(groups))
    (RESULT/'duplicates.json').write_text(json.dumps(summary,indent=2)+'\n')
    role_counts = Counter('/'.join((r['split'],'fake' if r['label'] else 'real',r['role'])) for r in rows)
    details = dict(by_split_label_role=dict(sorted(role_counts.items())),
                   label_conflict_components=sum(len({rows[i]['label'] for i in group})>1 for group in groups.values()),
                   largest_component=max(map(len,groups.values())),
                   components_spanning_splits=sum(len({rows[i]['split'] for i in group})>1 for group in groups.values()))
    (RESULT/'duplicate-audit-details.json').write_text(json.dumps(details,indent=2)+'\n')
    print(summary)

if __name__=='__main__': main()
