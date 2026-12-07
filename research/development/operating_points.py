"""Summarize fixed thresholds on saved predictions without fitting any parameters."""
import csv
import json
import math
from statistics import NormalDist

from inventory import RESULT


def wilson(events, total):
    z = NormalDist().inv_cdf(.975)
    rate = events / total
    center = (events + z*z / 2) / (total + z*z)
    half = z * math.sqrt(total*rate*(1-rate) + z*z / 4) / (total + z*z)
    return max(0., center-half), min(1., center+half)


def summarize(rows, source, name, threshold_name, threshold):
    matrix = [[0, 0], [0, 0]]
    unscored = 0
    for row in rows:
        field = 'probability' if threshold_name == 'calibrated_50' else 'logit'
        value = row[field]
        unscored += int(value == '')
        reject = value == '' or float(value) >= threshold
        matrix[int(row['label'])][int(reject)] += 1
    (tn, fp), (fn, tp) = matrix
    low_fp, high_fp = wilson(fp, tn+fp)
    low_fn, high_fn = wilson(fn, fn+tp)
    return dict(dataset=source, candidate=name, operating_point=threshold_name, threshold=threshold,
                n=len(rows), unscored=unscored, tn=tn, fp=fp, fn=fn, tp=tp,
                accuracy=(tn+tp)/len(rows), precision=tp/(tp+fp) if tp+fp else 0.,
                recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn), fpr=fp/(fp+tn), fnr=fn/(fn+tp),
                fpr_low95=low_fp, fpr_high95=high_fp, fnr_low95=low_fn, fnr_high95=high_fn)


def main():
    summaries = []
    for file in sorted((RESULT/'candidates').glob('*.json')):
        cfg = json.loads(file.read_text())
        name = cfg['candidate']
        with file.with_suffix('.csv').open() as f:
            rows = [dict(label=r['label'], logit=r['raw_logit'], probability=r['calibrated_fake_probability'])
                    for r in csv.DictReader(f) if r['role'] == 'comparison']
        sets = [('Kaggle comparison', rows)]
        external = RESULT/f'external-{name}.csv'
        if external.exists():
            with external.open() as f:
                sets.append(('DiffusionFace', list(csv.DictReader(f))))
        cal = cfg['calibration']
        thresholds = [('raw_50', 0.), ('calibrated_50', .5), ('fpr_01', cal['threshold_01']), ('fpr_05', cal['threshold_05'])]
        for source, observations in sets:
            for key, threshold in thresholds:
                summaries.append(summarize(observations, source, name, key, threshold))
    with (RESULT/'operating-points.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0]))
        w.writeheader()
        w.writerows(summaries)


if __name__ == '__main__':
    main()
