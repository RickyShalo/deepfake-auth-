"""Independent checks on the selection lock, external trial and processing diagnostics."""
import csv
import json
from collections import Counter
from hashlib import file_digest

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

from inventory import CACHE, RESULT, ROOT


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    lock = json.loads((RESULT/'locked.json').read_text())
    for file, expected in lock['files'].items():
        with (ROOT/file).open('rb') as f:
            assert file_digest(f,'sha256').hexdigest() == expected
    candidates = [json.loads(f.read_text()) for f in (RESULT/'candidates').glob('*.json')]
    acceptable = [v for v in candidates if v['comparison']['operational_fpr_01'] <= .015
                  and v['profile_mps']['median_ms'] <= 100]
    best = min(acceptable, key=lambda r:(r['comparison']['operational_fnr_01'],
               -r['comparison']['auc'], r['profile_mps']['median_ms']))
    assert best == lock['config']
    manifest = read_csv(RESULT/'external-inventory.csv')
    assert Counter(r['source'] for r in manifest) == {'real':1000, 'adm':500, 'sd21':500}
    allowed = {r['path']:r for r in manifest if r['eligible']=='True'}
    assert len({r['sha256'] for r in allowed.values()}) == len(allowed)
    assert all(r['overlap']=='False' for r in allowed.values())
    official = {r['sha256'] for r in read_csv(RESULT/'inventory.csv')}
    assert not any(r['sha256'] in official for r in allowed.values())
    reported = json.loads((RESULT/'external-metrics.json').read_text())
    assert set(reported) == {best['candidate'], 'baseline-whole-pretrained'}
    for name, metrics in reported.items():
        rows = read_csv(RESULT/f'external-{name}.csv')
        assert len(rows) == len(allowed) == metrics['attempts']
        assert {r['path'] for r in rows} == allowed.keys()
        for r in rows:
            assert (r['source'],r['label']) == (allowed[r['path']]['source'],allowed[r['path']]['label'])
        valid = [r for r in rows if r['logit']!='']
        y = np.array([int(r['label']) for r in valid])
        z = np.array([float(r['logit']) for r in valid])
        assert len(valid) == metrics['n'] and abs(roc_auc_score(y,z)-metrics['auc']) < 1e-12
        config = next(v for v in candidates if v['candidate'] == name)
        for key in ('01','05'):
            t = config['calibration']['threshold_'+key]
            assert confusion_matrix(y,z>=t,labels=[0,1]).tolist() == metrics['matrix_'+key]
        for source, group in metrics['by_source'].items():
            part = [r for r in rows if r['source'] == source]
            assert len(part) == group['n']
            threshold = config['calibration']['threshold_01']
            assert sum(r['logit']=='' or float(r['logit'])>=threshold for r in part)==group['rejected']
    checks = read_csv(RESULT/'processing-stress.csv')
    assert Counter(r['condition'] for r in checks) == dict.fromkeys(['original','jpeg80','jpeg95','resize128'],1000)
    comparison = {r['path'] for r in read_csv(RESULT/'candidates'/(best['candidate']+'.csv')) if r['role']=='comparison'}
    keyed = {(r['path'],r['condition']) for r in checks}
    assert len(keyed) == 4000 and all(p in comparison for p,_ in keyed)
    checksum_inputs = sorted((ROOT/'research/development').glob('*.py'))
    checksum_inputs += sorted((ROOT/'research/development').glob('*.sh'))
    checksum_inputs += sorted(p for p in (CACHE/'heads').iterdir() if p.suffix in ('.json','.npz'))
    checksum_inputs += sorted(p for p in RESULT.rglob('*') if p.is_file() and p.name not in ('experiment-files.json','verification.txt'))
    fingerprints = {}
    for path in checksum_inputs:
        with path.open('rb') as f:
            fingerprints[str(path.relative_to(ROOT))] = file_digest(f,'sha256').hexdigest()
    (RESULT/'experiment-files.json').write_text(json.dumps(fingerprints,indent=2)+'\n')
    print('Passed: frozen selection, external provenance/scores/counts/operating points, processing trial coverage.')


if __name__ == '__main__':
    main()
