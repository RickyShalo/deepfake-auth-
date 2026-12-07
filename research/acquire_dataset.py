"""Run only inside the disposable guest. Retrieve public data without credentials."""
import hashlib
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED, is_zipfile
from collections import Counter

ROOT = Path('/tmp/deepfake-auth-data')
REVISION = '1f99c8e831601e3a300dd3de670df23384a9be6c'
MIRROR = 'https://huggingface.co/datasets/RajuFace/140k-Real-and-Fake-Faces'
KAGGLE = 'https://www.kaggle.com/api/v1/datasets'
DATASET = 'xhlulu/140k-real-and-fake-faces'
OFFICIAL_SHA256 = 'ddaec55d781628e9f356543aa05c4946c3e6670b9232998b538579332ce6929f'

def fetch(url, path):
    request = urllib.request.Request(url, headers={'User-Agent': 'deepfake-auth-research/1.0'})
    with urllib.request.urlopen(request, timeout=90) as response, path.open('wb') as out:
        shutil.copyfileobj(response, out, 1024 * 1024)
    print(path.name, path.stat().st_size, flush=True)

def main():
    assert sys.platform == 'linux'
    assert not os.getenv('SSH_AUTH_SOCK')
    assert not any(v for k,v in os.environ.items() if k.lower() in ('http_proxy','https_proxy','all_proxy'))
    assert not any(l.split()[2] in ('9p','virtiofs','fuse.sshfs') for l in Path('/proc/mounts').read_text().splitlines())
    ROOT.mkdir(exist_ok=True)
    meta = ROOT/'metadata.json'
    fetch(f'{KAGGLE}/view/{DATASET}', meta)
    info = json.loads(meta.read_text())
    print({k:info.get(k) for k in ('title','currentVersionNumber','licenseName','totalBytes','description')},flush=True)
    fetch(f'{MIRROR}/raw/{REVISION}/README.md', ROOT/'mirror.md')
    print((ROOT/'mirror.md').read_text()[:3500], flush=True)
    tree = ROOT/'tree.json'
    fetch(f'https://huggingface.co/api/datasets/RajuFace/140k-Real-and-Fake-Faces/tree/{REVISION}/data', tree)
    for entry in json.loads(tree.read_text()):
        name = Path(entry['path']).name
        if name.startswith('test-') and name.endswith('.parquet'):
            path = ROOT/name
            if not path.exists() or path.stat().st_size != entry['size']:
                fetch(f'{MIRROR}/resolve/{REVISION}/{entry["path"]}?download=true', path)
            with path.open('rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest() == entry['lfs']['oid']
    archive = ROOT/'official.zip'
    version = int(info['currentVersionNumber'])
    assert version == 2 and info['ref'] == DATASET
    if not archive.exists() or not is_zipfile(archive):
        fetch(f'{KAGGLE}/download/{DATASET}?datasetVersionNumber={version}', archive)
    with archive.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest() == OFFICIAL_SHA256
    with ZipFile(archive) as src, ZipFile(ROOT/'verified-inputs.zip','w',ZIP_STORED) as out:
        tested = []
        counts = Counter()
        for name in src.namelist():
            parts = Path(name).parts
            if len(parts)>=3 and parts[-2] in ('real','fake') and parts[-1].lower().endswith(('.jpg','.png','.jpeg')):
                counts['/'.join(parts[-3:-1])] += 1
            if 'test' in parts and len(parts)>=3 and parts[-2] in ('real','fake') and parts[-1].lower().endswith(('.jpg','.png','.jpeg')):
                key = '/'.join(('test',*parts[-2:]))
                out.writestr(key,src.read(name))
                tested.append(key)
            elif name.lower().endswith('test.csv'):
                out.writestr('official-test.csv',src.read(name))
        out.writestr('counts.json',json.dumps(dict(counts)))
        assert len(set(tested))==len(tested)==20000
        for cls in ('real','fake'):
            assert sum(k.startswith('test/'+cls+'/') for k in tested)==10000
        for path in [meta,tree,ROOT/'mirror.md',*sorted(ROOT.glob('test-*.parquet'))]:
            out.write(path,path.name)
    with (ROOT/'verified-inputs.zip').open('rb') as f:
        print('Verified test inputs SHA256',hashlib.file_digest(f,'sha256').hexdigest(),flush=True)

if __name__=='__main__':
    main()
