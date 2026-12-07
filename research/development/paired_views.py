"""Compare views on exactly the same qualifying validation photographs."""
import csv
import json
from sklearn.metrics import roc_auc_score
from inventory import RESULT

def read(path):
    with path.open() as f:
        return {r['path']:r for r in csv.DictReader(f) if r['role']=='comparison' and r['raw_logit']}

def main():
    pairs=[]
    for whole in sorted((RESULT/'candidates').glob('*-whole-*.csv')):
        a=read(whole)
        for variant in ('pad','tight'):
            crop=whole.with_name(whole.name.replace('-whole-',f'-{variant}-'))
            if not crop.exists():continue
            b=read(crop)
            shared=sorted(a.keys()&b.keys())
            y=[int(a[k]['label']) for k in shared]
            pairs.append(dict(whole=whole.stem,alternative=crop.stem,shared=len(shared),
                 whole_auc=roc_auc_score(y,[float(a[k]['raw_logit']) for k in shared]),
                 cropped_auc=roc_auc_score(y,[float(b[k]['raw_logit']) for k in shared])))
    with (RESULT/'matched-views.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)

if __name__=='__main__':main()
