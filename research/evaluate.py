"""Score identical official test images through the whole-image and app detector paths."""
import argparse
from importlib.util import find_spec
import csv
import fcntl
import hashlib
import io
import json
import os
import platform
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
from PIL import Image
import torch
from huggingface_hub import try_to_load_from_cache

DETECTOR = 'prithivMLmods/Deep-Fake-Detector-v2-Model'
REVISION = '3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093'


def verify_cached_weights():
    """Verify cached files before importing app modules that initialize the models."""
    expected = json.loads((ROOT/'results/validation/weights.json').read_text())
    mtcnn_dir = Path(find_spec('facenet_pytorch').origin).parent/'data'
    for filename, digest in expected.items():
        if filename.endswith('vggface2.pt'):
            path = Path(torch.hub.get_dir()).parent/'checkpoints'/filename
        elif filename.endswith('.pt'):
            path = mtcnn_dir/filename
        else:
            cached = try_to_load_from_cache(DETECTOR, filename, revision=REVISION)
            if not isinstance(cached, str):
                raise FileNotFoundError(f'Missing pinned detector file: {filename}')
            path = Path(cached)
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                raise ValueError(f'Unexpected model file hash: {filename}')

verify_cached_weights()
import face_utils as app
import enroll
import verify

OUTPUT = ROOT/'results/validation'
FIELDS = ['image','actual','sha256','legacy_image','whole_score','whole_prediction','whole_seconds',
          'crop_score','crop_prediction','crop_seconds','face_error','auth_verdict','auth_reason',
          'auth_similarity','auth_seconds']

def load_protocol(threads):
    torch.set_num_threads(threads)
    config = app.detector.model.config
    assert config.id2label == {0:'Realism',1:'Deepfake'}
    assert app.FAKE_THRESHOLD == 0.5 and app.MATCH_THRESHOLD == 0.6 and app.FACE_CONFIDENCE == 0.95
    processor = app.detector.image_processor.to_dict()
    assert config._commit_hash == REVISION
    assert processor['size'] == {'height':224,'width':224}
    return dict(detector_revision=config._commit_hash,id2label=config.id2label,processor=processor,
                thresholds=dict(fake=app.FAKE_THRESHOLD,cosine=app.MATCH_THRESHOLD,confidence=app.FACE_CONFIDENCE),
                packages={x:version(x) for x in ('torch','torchvision','transformers','facenet-pytorch','Pillow','numpy','scikit-learn','pyarrow')},
                processor_device=str(app.detector.device),python=platform.python_version(),
                platform=platform.system()+' '+platform.release()+' '+platform.machine(),threads=threads)

def measure(image,row):
    start = perf_counter()
    score = app.get_fake_score(image)
    row.update(whole_score=score,whole_prediction=int(score>=0.5),whole_seconds=perf_counter()-start)
    start = perf_counter()
    try:
        _,cropped,_ = app.analyze_face(image)
    except ValueError as exc:
        if str(exc) != 'expected exactly one face in the photo':
            raise
        row['face_error'] = str(exc)
    else:
        score = app.get_fake_score(cropped)
        row.update(crop_score=score,crop_prediction=int(score>=app.FAKE_THRESHOLD))
    row['crop_seconds'] = perf_counter()-start
    if row['legacy_image']:
        start = perf_counter()
        ok,messages = verify.verify_user('study',image)
        row['auth_seconds'] = perf_counter()-start
        row['auth_verdict'] = 'accepted' if ok else 'rejected'
        row['auth_reason'] = messages[0]
        row['auth_similarity'] = next((s.split()[2] for s in messages if s.startswith('Cosine similarity:')), '')
        # Ensure the full route reached exactly the detector/identity stages predicted by the isolated stage run.
        if row.get('face_error'):
            assert not ok and 'expected exactly one' in messages[0]
        elif row['crop_prediction']:
            assert not ok and 'deepfake' in messages[0]
        else:
            assert row['auth_similarity']
    return row

def discard_incomplete_line(path):
    """A stopped CSV append can leave bytes after its last complete record."""
    with path.open('rb+') as f:
        size = f.seek(0, os.SEEK_END)
        if not size:
            return
        # All fields are one line. Bound the read to the observed row format.
        offset = max(0, size - 65536)
        f.seek(offset)
        tail = f.read()
        if not tail.endswith(b'\n'):
            last = tail.rfind(b'\n')
            if last < 0 and offset:
                raise ValueError('Unexpectedly long incomplete CSV record')
            f.truncate(offset + last + 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle',type=Path)
    p.add_argument('--threads',type=int,default=4)
    args = p.parse_args()
    protocol = load_protocol(args.threads)
    inputs = list(csv.DictReader((OUTPUT/'manifest.csv').open()))
    assert len(inputs)==20000 and len({r['image'] for r in inputs})==20000
    # Start with the archived sample for an early paired comparison.
    inputs.sort(key=lambda r:(not bool(r['legacy_image']),r['legacy_image'],r['image']))
    with tempfile.TemporaryDirectory() as temp, ZipFile(args.bundle) as archive:
        enroll.ENROLL_DIR = verify.ENROLL_DIR = Path(temp)
        photos = [ROOT/'samples'/f for f in ('enroll.png','enroll2.png','enroll3.png')]
        images = [Image.open(p).convert('RGB') for p in photos]
        success, enrollment = enroll.enroll_user('study',images)
        assert success
        ok,messages = verify.verify_user('study',images[0])
        assert ok
        protocol.update(enrollment=enrollment,reused_image_control=messages)
        protocol['manifest_sha256']=hashlib.sha256((OUTPUT/'manifest.csv').read_bytes()).hexdigest()
        outfile=OUTPUT/'predictions.csv'
        meta=OUTPUT/'protocol.json'
        if outfile.exists():
            assert json.loads(meta.read_text())==json.loads(json.dumps(protocol))
            discard_incomplete_line(outfile)
            with outfile.open() as f:
                reader=csv.DictReader(f)
                if reader.fieldnames is not None and reader.fieldnames != FIELDS:
                    raise ValueError('Saved predictions have a different schema')
                rows=list(reader)
            for expected,done in zip(inputs,rows,strict=False):
                assert all(expected[k]==done[k] for k in expected)
                assert done['whole_seconds'] and done['crop_seconds'] and (done['crop_score'] or done['face_error'])
                assert not done['legacy_image'] or done['auth_seconds']
            assert len(rows)<=len(inputs)
            offset=len(rows)
        else:
            offset=0
            meta.write_text(json.dumps(protocol,indent=2)+'\n')
        with outfile.open('a',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS)
            if f.tell()==0: writer.writeheader()
            for i,row in enumerate(inputs[offset:],offset+1):
                data=archive.read(row['image'])
                assert hashlib.sha256(data).hexdigest()==row['sha256']
                with Image.open(io.BytesIO(data)) as opened:
                    image=opened.convert('RGB')
                writer.writerow(measure(image,row))
                if i%50==0:
                    f.flush()
                    print(f'Scored {i}/{len(inputs)}',flush=True)

if __name__=='__main__':
    with (ROOT/'.runtime/benchmark/evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
