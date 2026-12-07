"""Quantify loss of frame context, aspect ratio and gate coverage in the development set."""
import csv
import json
from collections import Counter,defaultdict
import numpy as np
from inventory import RESULT

def main():
    with (RESULT/'inventory.csv').open() as f:
        labels={r['path']:(r['role'],'fake' if r['label']=='1' else 'real') for r in csv.DictReader(f) if r['role'] in ('train','comparison','calibration')}
    counts=defaultdict(Counter);measurements=defaultdict(list);seen=set()
    with (RESULT/'boxes.csv').open() as f:
        for r in csv.DictReader(f):
            assert r['path'] not in seen
            seen.add(r['path'])
            role,label=labels[r['path']]
            key=role+'/'+label
            count=int(r['count'])
            counts[key]['attempts']+=1
            counts[key]['one' if count==1 else 'none' if count==0 else 'multiple']+=1
            if count!=1: continue
            x,y,u,v=(float(r[k]) for k in ('x1','y1','x2','y2'))
            w=u-x;h=v-y
            outside=x<0 or y<0 or u>256 or v>256
            padded=(min(256,u+.1*w)-max(0,x-.1*w))*(min(256,v+.1*h)-max(0,y-.1*h))/256**2
            measurements[key].append((w*h/256**2,padded,w/h,outside))
    assert seen==labels.keys()
    result={}
    for key,data in measurements.items():
        a=np.array(data)
        result[key]=dict(counts=counts[key],median_tight_frame_area=float(np.median(a[:,0])),
                         median_padded_frame_area=float(np.median(a[:,1])),median_tight_width_over_height=float(np.median(a[:,2])),
                         tight_boxes_extending_outside=int(a[:,3].sum()))
    (RESULT/'crop-audit.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
