"""Cache the application's qualifying MTCNN box for development images only."""
import csv
import io
from itertools import islice
from zipfile import ZipFile

import torch
from facenet_pytorch import MTCNN
from PIL import Image
from inventory import CACHE, RESULT

def main():
    torch.set_num_threads(4)
    net=MTCNN(image_size=160,margin=12)
    dst=RESULT/'boxes.csv'
    done=set()
    if dst.exists():
        with dst.open() as f:
            done={r['path'] for r in csv.DictReader(f)}
    with (RESULT/'inventory.csv').open() as manifest, ZipFile(CACHE/'official.zip') as z, dst.open('a',newline='') as out:
        rows=(r for r in csv.DictReader(manifest) if r['role'] in ('train','calibration','comparison') and r['path'] not in done)
        writer=csv.writer(out)
        if not out.tell():writer.writerow(['path','count','x1','y1','x2','y2'])
        for batch_id in range(100000):
            batch=list(islice(rows,32))
            if not batch:break
            images=[Image.open(io.BytesIO(z.read(r['path']))).convert('RGB') for r in batch]
            boxes,probs=net.detect(images)
            for r,bb,pp in zip(batch,boxes,probs):
                kept=[] if bb is None else bb[pp>=.95]
                writer.writerow([r['path'],len(kept),*(kept[0] if len(kept)==1 else ['']*4)])
            if batch_id%32==0:out.flush()
    print('Completed development localization',flush=True)

if __name__=='__main__':main()
