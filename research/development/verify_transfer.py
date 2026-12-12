"""Check the guest-emitted transfer digest and record external archive provenance."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from inventory import CACHE, RESULT
ARCHIVE_MD5 = {
    'Real.tar': '72379bcecf6382d7999cce59b33dfcdc',
    'ADM.tar': '8a047a474f411d14309932d04ab14c2d',
    'stable_diffusion_v_2_1_text2img_p0g5.tar': '55bd322166cfdb3bda9aa05cb5a545aa',
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('guest_sha256', help='SHA-256 printed inside Lima after building external.zip')
    expected = parser.parse_args().guest_sha256
    archive = CACHE/'external.zip'
    with archive.open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError('The guest and host transfer digests differ')
    with ZipFile(archive) as z:
        provenance = json.loads(z.read('provenance.json'))
        assert z.testzip() is None
    sources = {}
    for r in provenance:
        filename = r['archive']
        details = dict(record=r['record'], archive=filename, md5=ARCHIVE_MD5[filename],
                       sha256=r['archive_sha256'], source=r['group'])
        assert sources.setdefault(filename, details) == details
    assert set(sources) == set(ARCHIVE_MD5)
    (RESULT/'external-sources.json').write_text(json.dumps(dict(guest_and_host_sha256=actual,
          archives=list(sources.values())), indent=2)+'\n')
    with (RESULT/'external-provenance.csv').open('w', newline='') as f:
        fields = ['record','archive','group','member','image_sha256']
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(provenance)
    print('Verified transfer, ZIP CRCs and source metadata', actual)


if __name__ == '__main__':
    main()
