"""Lock one comparison winner before reading external scores."""
import hashlib
import json

from inventory import CACHE,RESULT

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    records=[json.loads(p.read_text()) for p in sorted((RESULT/'candidates').glob('*.json'))]
    required={f'{a}-{v}-{h}' for a in ('clip','dino') for v in ('whole','pad') for h in ('logistic','xgboost','mlp')}
    required.update(f'{a}-{v}-pretrained' for a in ('baseline','sdxl','community') for v in ('whole','tight','pad'))
    assert required.issubset({r['candidate'] for r in records})
    eligible=[r for r in records if r['comparison']['operational_fpr_01']<=.015 and r['profile_mps']['median_ms']<=100]
    if not eligible:raise ValueError('No candidate satisfies the operational FPR and latency limits.')
    best=min(eligible,key=lambda r:(r['comparison']['operational_fnr_01'],-r['comparison']['auc'],r['profile_mps']['median_ms']))
    if best['comparison']['operational_fnr_01']>.1 and not any(r['alias'].startswith('tuned') for r in records):
        raise ValueError('Fine-tuning indicated before final lock.')
    name=best['candidate']
    files=[RESULT/'inventory.csv',RESULT/'sources.json',RESULT/'candidates'/(name+'.json')]
    files += [RESULT/'candidates'/(name+'.csv'), RESULT/'candidates/baseline-whole-pretrained.json']
    files += list((CACHE/'heads').glob(name+'.*'))
    sources = json.loads((RESULT/'sources.json').read_text())
    if best['alias'] in sources:
        for file, expected in sources[best['alias']]['sha256'].items():
            artifact = CACHE/best['alias']/file
            assert digest(artifact) == expected
            files.append(artifact)

    if best['alias'].startswith('tuned'):
        files.append(CACHE/best['alias']/'model.safetensors')
    lock=dict(candidate=name,config=best,files={str(p.relative_to(RESULT.parents[1])):digest(p) for p in files})
    path=RESULT/'locked.json'
    if path.exists():assert json.loads(path.read_text())==lock
    else:path.write_text(json.dumps(lock,indent=2)+'\n')
    print('Locked',name)

if __name__=='__main__':main()
