"""Compute fake-positive metrics from saved observations only."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/validation'

def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def classification_metrics(actual, predictions):
    tn,fp,fn,tp = map(int,confusion_matrix(actual,predictions,labels=[0,1]).ravel())
    return dict(matrix=[[tn,fp],[fn,tp]],accuracy=accuracy_score(actual,predictions),
                precision=precision_score(actual,predictions,zero_division=0),
                recall=recall_score(actual,predictions),f1=f1_score(actual,predictions),
                false_positive_rate=fp/(tn+fp),false_negative_rate=fn/(fn+tp))

def metrics(rows, score_key, time_key):
    scored = [r for r in rows if r[score_key] != '']
    y = [int(r['actual']) for r in scored]
    s = [float(r[score_key]) for r in scored]
    assert all(np.isfinite(s)) and all(0<=v<=1 for v in s)
    pred = [int(v>=0.5) for v in s]
    times = [float(r[time_key]) for r in scored]
    assert all(np.isfinite(t) and t>0 for t in times)
    return dict(n=len(scored),attempts=len(rows),**classification_metrics(y,pred),roc_auc=roc_auc_score(y,s),
                mean_seconds=mean(times),median_seconds=median(times),
                mean_seconds_all_attempts=mean(float(r[time_key]) for r in rows))

def main():
    old = records(ROOT/'results/predictions.csv')
    current = records(OUT/'predictions.csv')
    manifest = {r['image']:r for r in records(OUT/'manifest.csv')}
    assert len(old)==1000 and len(manifest)==len(current)==len({r['image'] for r in current})==20000
    for r in current:
        assert all(r[k]==v for k,v in manifest[r['image']].items())
        for method in ('whole','crop'):
            if r[method+'_score']:
                assert int(r[method+'_prediction'])==int(float(r[method+'_score'])>=0.5)
    subset=[r for r in current if r['legacy_image']]
    index={r['image']:r for r in old}
    assert len(subset)==len({r['legacy_image'] for r in subset})==len(index)==1000
    for r in subset:
        assert index[r['legacy_image']]['actual']==r['actual']
    delta=[abs(float(r['whole_score'])-float(index[r['legacy_image']]['deepfake_score'])) for r in subset]
    report={'archived_1000':metrics(old,'deepfake_score','inference_seconds'),
            'archive_agreement':dict(max_abs_score_delta=max(delta),mean_abs_score_delta=mean(delta),
            prediction_disagreements=sum(r['whole_prediction']!=index[r['legacy_image']]['predicted'] for r in subset))}
    for key,rows in [('historical_1000',subset),('official_20000',current)]:
        valid=[r for r in rows if r['crop_score']]
        report[key]=dict(whole=metrics(rows,'whole_score','whole_seconds'),
                         whole_on_crop_eligible=metrics(valid,'whole_score','whole_seconds'),
                         crop=metrics(rows,'crop_score','crop_seconds'),
                         no_crop_by_actual=dict(Counter(r['actual'] for r in rows if not r['crop_score'])),
                         prediction_disagreements=sum(r['whole_prediction']!=r['crop_prediction'] for r in valid))
        # Operational screen treats failure to localize as rejection; retain its separate reason above.
        outcomes=[int(not r['crop_score'] or r['crop_prediction']=='1') for r in rows]
        report[key]['screen'] = dict(
            n=len(rows), attempts=len(rows), roc_auc=None, mean_seconds=mean(float(r['crop_seconds']) for r in rows),
            **classification_metrics([int(r['actual']) for r in rows],outcomes))
    assert all(r['auth_verdict'] in {'accepted','rejected'} for r in subset)
    report['photo_login_1000']={
        'by_label_and_reason':dict(Counter(('fake' if r['actual']=='1' else 'real')+' | '+r['auth_reason'] for r in subset)),
        'accepted':sum(r['auth_verdict']=='accepted' for r in subset),'mean_seconds':mean(float(r['auth_seconds']) for r in subset)}
    replay = records(OUT/'original-replay/predictions.csv')
    replay_index = {r['image']:r for r in replay}
    assert len(replay)==len(replay_index)==1000 and index.keys()==replay_index.keys()
    for r in [*old, *replay]:
        assert int(r['predicted']) == int(float(r['deepfake_score'])>=0.5)
        assert r['actual']==index[r['image']]['actual']
    report['original_script_replay'] = metrics(replay,'deepfake_score','inference_seconds')
    report['original_script_replay']['archive_decision_differences'] = sum(
        r['predicted']!=index[r['image']]['predicted'] for r in replay)
    report['original_script_replay']['archive_max_abs_score_delta'] = max(
        abs(float(r['deepfake_score'])-float(index[r['image']]['deepfake_score'])) for r in replay)
    older = records(OUT/'original-replay/photo.csv')
    old_photo = {r['image']:r for r in older}
    assert len(older)==len(old_photo)==1000 and set(old_photo)=={r['image'] for r in subset}
    report['original_photo_comparison'] = {
        'n':len(older),'mean_seconds':mean(float(r['auth_seconds']) for r in older),
        **{key+'_differences':sum(r[key]!=old_photo[r['image']][key] for r in subset)
           for key in ('actual','auth_verdict','auth_reason','auth_similarity')}}
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
