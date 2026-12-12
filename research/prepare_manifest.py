"""Match the pinned mirror to Kaggle by content and reproduce the original reservoir."""
import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict, deque
from pathlib import Path
from zipfile import ZipFile

REVISION = '1f99c8e831601e3a300dd3de670df23384a9be6c'
DATASET = 'xhlulu/140k-real-and-fake-faces'
OFFICIAL_SHA256 = 'ddaec55d781628e9f356543aa05c4946c3e6670b9232998b538579332ce6929f'

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.runtime/benchmark'
RESULTS = ROOT / 'results/validation'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = {}
    by_content = defaultdict(deque)
    with ZipFile(args.bundle) as archive:
        for entry in sorted(archive.namelist()):
            path = Path(entry)
            if path.parts[:1] != ('test',):
                if entry.startswith('test-') and path.suffix == '.parquet' and entry == path.name:
                    with archive.open(entry) as src, (CACHE/path.name).open('wb') as dst:
                        shutil.copyfileobj(src,dst)
                continue
            assert len(path.parts)==3 and path.parts[1] in ('real','fake')
            assert entry not in rows and path.suffix.lower() in ('.jpg','.jpeg','.png')
            label = int(path.parts[1] == 'fake')
            image = archive.read(entry)
            digest = hashlib.sha256(image).hexdigest()
            by_content[label,digest].append(entry)
            rows[entry] = dict(image=entry,actual=label,sha256=digest,legacy_image='')
        for name in ('counts.json','official-test.csv','tree.json','metadata.json','mirror.md'):
            if name in archive.namelist():
                (CACHE/name).write_bytes(archive.read(name))
    assert Counter(r['actual'] for r in rows.values()) == {0:10000,1:10000}
    with (CACHE/'official-test.csv').open() as f:
        official = list(csv.DictReader(f))
    assert len(official) == len({r['path'] for r in official}) == len(rows)
    for record in official:
        assert (record['label'],record['label_str']) in {('1','real'),('0','fake')}
        assert rows[record['path']]['actual'] == int(record['label_str']=='fake')
    rng = random.Random(42)
    counts = Counter()
    chosen = [[],[]]
    meta = json.loads((CACHE/'metadata.json').read_text())
    assert meta['ref'] == DATASET and meta['currentVersionNumber'] == 2
    tree = json.loads((CACHE/'tree.json').read_text())
    shard_hashes = {e['path']:e['lfs']['oid'] for e in tree if e['path'].startswith('data/test-')}
    assert len(shard_hashes) == 2
    for shard_path, expected_hash in sorted(shard_hashes.items()):
        shard = CACHE/Path(shard_path).name
        with shard.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest() == expected_hash
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=128, columns=['image','label']):
            for row in batch.to_pylist():
                label = row['label']
                digest = hashlib.sha256(row['image']['bytes']).hexdigest()
                entry = by_content[label,digest].popleft()
                counts[label] += 1
                if len(chosen[label]) < 500:
                    chosen[label].append(entry)
                else:
                    index = rng.randrange(counts[label])
                    if index < 500:
                        chosen[label][index] = entry
    assert counts == {0:10000,1:10000} and not any(by_content.values())
    for label, name in enumerate(('real','fake')):
        for i, entry in enumerate(chosen[label],1):
            rows[entry]['legacy_image'] = f'datasets/selected/{name}/{name}_{i:04}.jpg'
    out = RESULTS/'manifest.csv'
    with out.with_suffix('.tmp').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=['image','actual','sha256','legacy_image'])
        writer.writeheader()
        writer.writerows(rows.values())
    out.with_suffix('.tmp').replace(out)
    with args.bundle.open('rb') as f:
        bundle_hash = hashlib.file_digest(f,'sha256').hexdigest()
    provenance = {
        'kaggle_ref': meta['ref'],
        'kaggle_version': meta['currentVersionNumber'],
        'kaggle_license_field': meta['licenseName'],
        'official_archive_sha256': OFFICIAL_SHA256,
        'official_split_counts': json.loads((CACHE/'counts.json').read_text()),
        'bundle_sha256_this_run': bundle_hash,
        'mirror_revision': REVISION,
        'mirror_parquet_sha256': shard_hashes,
        'kaggle_csv_numeric_labels': {'0':'fake','1':'real'},
        'benchmark_numeric_labels': {'0':'real','1':'fake'},
        'verified_test_entries': len(rows),
        'unique_test_hashes': len({r['sha256'] for r in rows.values()}),
        'official_test_csv_sha256': hashlib.sha256((CACHE/'official-test.csv').read_bytes()).hexdigest(),
    }
    (RESULTS/'dataset.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print('Matched all 20,000 official image bytes and labels. Restored 1,000 historical aliases.')

if __name__ == '__main__':
    main()
