"""Render the low-FPR trade-off and the fixed threshold's transfer to a new source."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

from inventory import RESULT


def main():
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    fig, (roc, rates) = plt.subplots(1,2,figsize=(12,4.7), layout='constrained')
    palette = ['#005b73','#af5f00','#7357a3','#536071','#9d4b67']
    names = [('community-whole-pretrained','Community Forensics'),('clip-whole-mlp','CLIP + MLP'),
             ('dino-whole-mlp','DINOv2 + MLP'),('baseline-whole-pretrained','Incumbent ViT'),
             ('sdxl-whole-pretrained','Organika SDXL')]
    for (candidate, label), color in zip(names,palette):
        with (RESULT/'candidates'/(candidate+'.csv')).open() as f:
            rows = [r for r in csv.DictReader(f) if r['role']=='comparison']
        fp, tp, _ = roc_curve([int(r['label']) for r in rows],[float(r['raw_logit']) for r in rows])
        roc.step(fp*100,tp*100,where='post',color=color,lw=1.8,label=label)
        cfg = json.loads((RESULT/'candidates'/(candidate+'.json')).read_text())['comparison']
        roc.scatter(100*cfg['fpr_01'],100*(1-cfg['fnr_01']),s=28,color=color,zorder=5)
    roc.set(xlabel='Real images flagged (%)',ylabel='Synthetic images detected (%)',xlim=(0,5),ylim=(0,101.5),
            title='Whole-image validation near the operating point')
    roc.legend(loc='center right', frameon=False)
    winner = json.loads((RESULT/'locked.json').read_text())['candidate']
    ext = json.loads((RESULT/'external-metrics.json').read_text())[winner]
    val = json.loads((RESULT/'candidates'/(winner+'.json')).read_text())['comparison']
    labels = ['Kaggle real','DiffusionFace real','Kaggle synthetic','DiffusionFace ADM','DiffusionFace SD 2.1']
    counts = [val['matrix_01'][0][1],ext['by_source']['real']['rejected'],val['matrix_01'][1][1],
              ext['by_source']['adm']['rejected'],ext['by_source']['sd21']['rejected']]
    totals = [sum(val['matrix_01'][0]),ext['by_source']['real']['n'],sum(val['matrix_01'][1]),
              ext['by_source']['adm']['n'],ext['by_source']['sd21']['n']]
    values = [100*k/n for k,n in zip(counts,totals)]
    bars = rates.barh(labels, values, color=['#9d4b67']*2+['#005b73']*3)
    rates.invert_yaxis()
    rates.set(xlim=(0,119),xticks=[0,25,50,75,100],xlabel='Images flagged (%)',title='Locked detector at one fixed threshold')
    rates.bar_label(bars,labels=[f'{v:.1f}%' for v in values],padding=3,fontsize=9)
    for ax in (roc,rates):
        ax.set_axisbelow(True)
        ax.grid(axis='x',alpha=.18)
    fig.savefig(RESULT/'detector-comparison.png',dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
