"""Describe image encoding by class on development data for interpretation of the detector study."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image, JpegImagePlugin

from inventory import CACHE, RESULT


def main():
    with (RESULT/'inventory.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['role'] in ('train','calibration','comparison')]
    sizes = defaultdict(list)
    profiles = defaultdict(Counter)
    with ZipFile(CACHE/'official.zip') as archive:
        for r in rows:
            data = archive.read(r['path'])
            with Image.open(BytesIO(data)) as im:
                tables = json.dumps(getattr(im, 'quantization', {}),sort_keys=True).encode()
                sha = hashlib.sha256(tables).hexdigest()
                chroma = JpegImagePlugin.get_sampling(im) if im.format == 'JPEG' else None
                key = (r['role'],r['label'])
                shape = (im.width, im.height, im.format, im.mode, chroma, sha)
                profiles[key][shape] += 1
                sizes[key].append(len(data))
    results = {}
    for key, counts in profiles.items():
        results['/'.join(key)] = dict(n=len(sizes[key]), p10_median_p90_bytes=np.percentile(sizes[key],[10,50,90]).tolist(),
            profiles=[dict(width=w,height=h,format=fmt,mode=mode,jpeg_sampling=chroma,
                           quantization_sha256=sha, n=n) for (w,h,fmt,mode,chroma,sha),n in counts.most_common()])
    (RESULT/'encoding-audit.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    main()
