"""Prepare a sealed deterministic sample in the guest without evaluating any model."""
import hashlib
import io
import json
import os
import tarfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

ARCHIVE_MD5 = {
    'Real.tar': '72379bcecf6382d7999cce59b33dfcdc',
    'ADM.tar': '8a047a474f411d14309932d04ab14c2d',
    'stable_diffusion_v_2_1_text2img_p0g5.tar': '55bd322166cfdb3bda9aa05cb5a545aa',
}

def main():
    assert not os.getenv('SSH_AUTH_SOCK') and not any(l.split()[2] in ('9p','virtiofs','fuse.sshfs') for l in Path('/proc/mounts').read_text().splitlines())
    assert not any(v for k,v in os.environ.items() if k.lower() in ('http_proxy','https_proxy','all_proxy'))
    root=Path('/tmp/dfa-development')
    meta=[]
    with zipfile.ZipFile(root/'external.zip','w') as out:
        for record,name,group,n in [(10865300,'Real.tar','real',1000),(10865300,'ADM.tar','adm',500),
                                    (10865065,'stable_diffusion_v_2_1_text2img_p0g5.tar','sd21',500)]:
            with urlopen(f'https://zenodo.org/api/records/{record}',timeout=90) as r: files=json.load(r)['files']
            entry=next(e for e in files if e['key']==name)
            assert entry['checksum'] == 'md5:' + ARCHIVE_MD5[name]
            path=root/name
            if not path.exists() or path.stat().st_size!=entry['size']:
                import shutil
                with urlopen(entry['links']['self'],timeout=120) as r,path.open('wb') as f:shutil.copyfileobj(r,f,1024*1024)
            with path.open('rb') as f: assert 'md5:'+hashlib.file_digest(f,'md5').hexdigest()==entry['checksum']
            with path.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
            with tarfile.open(path) as tar:
                members=[m for m in tar if m.isfile() and m.name.lower().endswith(('.jpg','.jpeg','.png','.webp')) and not Path(m.name).name.startswith('._')]
                members.sort(key=lambda m:hashlib.sha256(m.name.encode()).digest())
                assert len(members)>=n
                for i,m in enumerate(members[:n]):
                    data=tar.extractfile(m).read()
                    out.writestr(group+'/'+str(i)+Path(m.name).suffix,data)
                    meta.append(dict(record=record,archive=name,archive_sha256=sha,member=m.name,
                                     image_sha256=hashlib.sha256(data).hexdigest(),group=group))
            path.unlink()
            print('Verified and reserved',name,n,flush=True)
        out.writestr('provenance.json',json.dumps(meta))
    with (root/'external.zip').open('rb') as f:print(hashlib.file_digest(f,'sha256').hexdigest(),flush=True)

if __name__=='__main__':main()
