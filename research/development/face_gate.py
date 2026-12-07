"""Diagnostic overlay of the existing single-face gate on whole-image detector decisions."""
import csv
import json
from inventory import RESULT

def main():
    with (RESULT/'boxes.csv').open() as f:
        counts={r['path']:int(r['count']) for r in csv.DictReader(f)}
    results={}
    for cfg_path in sorted((RESULT/'candidates').glob('*-whole-*.json')):
        cfg=json.loads(cfg_path.read_text())
        ct=cfg['calibration']['threshold_01']
        cm=[[0,0],[0,0]]
        with cfg_path.with_suffix('.csv').open() as f:
            for r in csv.DictReader(f):
                if r['role']!='comparison':continue
                reject=counts[r['path']]!=1 or float(r['raw_logit'])>=ct
                cm[int(r['label'])][int(reject)]+=1
        (tn,fp),(fn,tp)=cm
        results[cfg['candidate']]=dict(matrix=cm,real_rejection_rate=fp/(tn+fp),synthetic_pass_rate=fn/(fn+tp))
    (RESULT/'mandatory-face-gate.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results)

if __name__=='__main__':main()
