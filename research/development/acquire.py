"""Run under Python 3.12 inside the isolated disposable guest."""
import hashlib
import json
import os
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

OUT = Path('/tmp/dfa-development')
MODELS = {
    'clip': ('laion/CLIP-ViT-B-32-laion2B-s34B-b79K','1a25a446712ba5ee05982a381eed697ef9b435cf'),
    'dino': ('facebook/dinov2-small','ed25f3a31f01632728cabb09d1542f84ab7b0056'),
    'sdxl': ('Organika/sdxl-detector','b37fede8562cb72b89ec201c0987f96ba21b518a'),
    'community': ('buildborderless/CommunityForensics-DeepfakeDet-ViT','ac6ee457bea904a373065754107451793b56db00'),
}

def request(url):
    return urlopen(Request(url,headers={'User-Agent':'DeepfakeAuth-research'}),timeout=120)

def fetch(url,path,expected,git_blob=False):
    if not path.exists():
        temp=path.with_suffix(path.suffix+'.part')
        with request(url) as src,temp.open('wb') as dst:
            shutil.copyfileobj(src,dst,1024*1024)
        temp.replace(path)
    with path.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    actual=digest
    if git_blob:
        data=path.read_bytes()
        actual=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
    if actual!=expected:
        raise ValueError(f'Unexpected hash for {path.name}')
    print(path.name,path.stat().st_size,digest,flush=True)
    return digest

def main():
    assert not os.environ.get('SSH_AUTH_SOCK') and not any(v for k,v in os.environ.items() if k.lower() in ('http_proxy','https_proxy','all_proxy'))
    assert not any(l.split()[2] in ('virtiofs','9p','fuse.sshfs') for l in Path('/proc/mounts').read_text().splitlines())
    OUT.mkdir(exist_ok=True)
    record={}
    for alias,(name,rev) in MODELS.items():
        with request(f'https://huggingface.co/api/models/{name}/revision/{rev}?blobs=true') as r: meta=json.load(r)
        rev=meta['sha']
        dest=OUT/alias
        dest.mkdir(exist_ok=True)
        hashes={}
        for entry in meta['siblings']:
            fn=entry['rfilename']
            if fn not in ('config.json','model.safetensors','preprocessor_config.json','README.md'):continue
            lfs=entry.get('lfs')
            hashes[fn]=fetch(f'https://huggingface.co/{name}/resolve/{rev}/{fn}',dest/fn,lfs['sha256'] if lfs else entry['blobId'],not lfs)
        record[alias]=dict(repo=name,revision=rev,sha256=hashes)
        (OUT/'sources.json').write_text(json.dumps(record,indent=2))
    with request('https://pypi.org/pypi/xgboost/2.1.4/json') as r: meta=json.load(r)
    wheel=next(w for w in meta['urls'] if w['filename'].endswith('macosx_12_0_arm64.whl'))
    fetch(wheel['url'],OUT/wheel['filename'],wheel['digests']['sha256'])
    fetch('https://www.kaggle.com/api/v1/datasets/download/xhlulu/140k-real-and-fake-faces?datasetVersionNumber=2',OUT/'official.zip','ddaec55d781628e9f356543aa05c4946c3e6670b9232998b538579332ce6929f')

if __name__=='__main__':
    main()
