"""Replay the two archived scripts outside the project and retain their numerical output."""
from contextlib import chdir
import csv
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/'.runtime/benchmark'
OUT = ROOT/'results/validation/original-replay'
SCRIPT_BLOBS = {
    'extract_samples.py': '303aa2a52d738befbf044a167655a09d8ce431f8',
    'evaluate_dataset.py': '9b3d649a3a7ca999eb58d5f22c90ce32b5ff60f4',
}

def replay_photo_login(work):
    """Run the project’s pre-challenge photo verifier on the same selected inputs."""
    from PIL import Image
    import torch
    from zipfile import ZipFile
    import io

    blobs = {
        'face_utils.py': 'b71e4dbd01210c723c655fbc701d64ba218bc03f',
        'verify.py': 'ef7f5ca727bd994bff0224f0ed6388358a25de7a',
        'enroll.py': 'ef9c592af21bf9e9e7dfe55c1e9c04ca1b71380d',
    }
    for filename, oid in blobs.items():
        code = subprocess.check_output(['git','cat-file','blob',oid],cwd=ROOT)
        (work/filename).write_bytes(code)
    sys.path.insert(0,str(work))
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    torch.set_num_threads(4)
    with chdir(work):
        from enroll import enroll_user
        from verify import verify_user

        photos = [Image.open(ROOT/'samples'/n).convert('RGB')
                  for n in ('enroll.png','enroll2.png','enroll3.png')]
        accepted, _ = enroll_user('study',photos)
        assert accepted
        with (ROOT/'results/validation/manifest.csv').open() as f:
            subset = sorted((r for r in csv.DictReader(f) if r['legacy_image']),
                            key=lambda r:r['legacy_image'])
        assert len(subset)==1000
        with ZipFile(CACHE/'verified-inputs.zip') as bundle, (work/'photo.csv').open('w',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['image','actual','auth_verdict','auth_reason','auth_similarity','auth_seconds'])
            for row in subset:
                data = bundle.read(row['image'])
                assert hashlib.sha256(data).hexdigest()==row['sha256']
                image = Image.open(io.BytesIO(data)).convert('RGB')
                start = perf_counter()
                ok, messages = verify_user('study',image)
                elapsed = perf_counter()-start
                cosine = next((m.split()[2] for m in messages if m.startswith('Cosine similarity:')), '')
                writer.writerow([row['image'],row['actual'],'accepted' if ok else 'rejected',messages[0],cosine,elapsed])
        shutil.copyfile(work/'photo.csv',OUT/'photo.csv')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        env['MPLCONFIGDIR'] = str(work/'matplotlib')
        (work/'datasets/140k').mkdir(parents=True)
        (work/'datasets/140k/data').symlink_to(CACHE,target_is_directory=True)
        for name, expected_blob in SCRIPT_BLOBS.items():
            script = (ROOT/name).read_bytes()
            header = f'blob {len(script)}\0'.encode()
            assert hashlib.sha1(header + script).hexdigest() == expected_blob
            (work/name).write_bytes(script)
            subprocess.run([sys.executable, name], cwd=work,env=env,check=True)
            if name=='extract_samples.py':
                with (ROOT/'results/validation/manifest.csv').open() as f:
                    selected = {r['legacy_image']:r['sha256'] for r in csv.DictReader(f) if r['legacy_image']}
                assert len(selected)==1000
                for alias,digest in selected.items():
                    assert hashlib.sha256((work/alias).read_bytes()).hexdigest()==digest
        for name in ('predictions.csv','metrics.txt'):
            shutil.copyfile(work/'results'/name,OUT/name)
        replay_photo_login(work)
    print('Verified 1,000 extracted byte hashes. Saved original implementation replay.')

if __name__=='__main__':
    main()
