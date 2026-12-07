"""Cache frozen embeddings or detector logits, with no official-test inference."""
import argparse
import csv
import hashlib
import io
import json
import os
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

os.environ['HF_HUB_OFFLINE']=os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoImageProcessor, AutoModel, AutoModelForImageClassification, CLIPVisionModelWithProjection
from inventory import CACHE, RESULT, ROOT

EMBEDDERS=('clip','dino')

def read_rows(alias):
    with (RESULT/'inventory.csv').open() as f:
        allowed={'calibration','comparison'}
        if alias in EMBEDDERS:allowed.add('train')
        return [r for r in csv.DictReader(f) if r['role'] in allowed]

def load_boxes():
    with (RESULT/'boxes.csv').open() as f:
        return {r['path']:tuple(float(r[k]) for k in ('x1','y1','x2','y2')) if r['count']=='1' else None for r in csv.DictReader(f)}

def image_view(im,view,b):
    if view=='whole': return im
    if view=='tight': return im.crop(b)
    x,y,u,v=b
    dx=(u-x)*.1
    dy=(v-y)*.1
    return im.crop((max(0,x-dx),max(0,y-dy),min(im.width,u+dx),min(im.height,v+dy)))

def load_model(alias,device):
    path=CACHE/alias
    if alias=='baseline':
        path=snapshot_download('prithivMLmods/Deep-Fake-Detector-v2-Model',
                               revision='3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093',local_files_only=True)
    cfg=AutoConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    cls=CLIPVisionModelWithProjection if alias=='clip' else AutoModel if alias=='dino' else AutoModelForImageClassification
    model,info=cls.from_pretrained(path,local_files_only=True,use_safetensors=True,output_loading_info=True)
    assert not info['missing_keys'] and not info['mismatched_keys'] and not info['error_msgs'],info
    model.eval().to(device)
    # Keep float32 for reference. No mixed precision or quantization changes.
    if alias=='community':
        spec=json.loads((path/'preprocessor_config.json').read_text())
        assert cfg.num_attention_heads==6 and cfg.intermediate_size==1536 and cfg.num_labels==1
    else:
        spec=AutoImageProcessor.from_pretrained(path,local_files_only=True).to_dict()
    return model,cfg,spec

def transform(im,cfg):
    interp={2:InterpolationMode.BILINEAR,3:InterpolationMode.BICUBIC}[cfg['resample']]
    size=cfg['size']
    target=size['shortest_edge'] if 'shortest_edge' in size else [size['height'],size['width']]
    im=TF.resize(im,target,interpolation=interp)
    if cfg.get('do_center_crop'):
        s=cfg['crop_size']
        h,w=(s,s) if isinstance(s,int) else (s['height'],s['width'])
        x=(im.width-w)//2; y=(im.height-h)//2
        im=im.crop((x,y,x+w,y+h))
    a=np.asarray(im,dtype=np.float32)*np.float32(cfg.get('rescale_factor',1/255))
    a=(a-np.asarray(cfg['image_mean'],dtype=np.float32))/np.asarray(cfg['image_std'],dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2,0,1)))

def infer(model,alias,x,cfg):
    with torch.inference_mode():
        out=model(pixel_values=x)
        if alias=='clip':return torch.nn.functional.normalize(out.image_embeds,dim=-1)
        if alias=='dino':return torch.nn.functional.normalize(out.last_hidden_state[:,0],dim=-1)
        if alias=='community':return out.logits
        labels=[str(cfg.id2label[i]).lower() for i in range(cfg.num_labels)]
        pos=next(i for i,label in enumerate(labels) if label in ('deepfake','artificial','fake','ai','sdxl'))
        return (out.logits[:,pos]-out.logits[:,1-pos])[:,None]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('alias',choices=(*EMBEDDERS,'sdxl','community','baseline'))
    p.add_argument('views',nargs='+',choices=('whole','tight','pad'))
    p.add_argument('--device',default='mps',choices=('mps','cpu'))
    p.add_argument('--batch',type=int,default=32)
    args=p.parse_args()
    torch.set_num_threads(2)
    model,cfg,spec=load_model(args.alias,args.device)
    rows=read_rows(args.alias)
    boxes=load_boxes() if any(v!='whole' for v in args.views) else {}
    if boxes:assert all(r['path'] in boxes for r in rows)
    for view in args.views:
        stem=f'{args.alias}-{view}'
        outfile=CACHE/(stem+'.npy')
        finished=RESULT/(stem+'-run.json')
        manifest_hash=hashlib.sha256((RESULT/'inventory.csv').read_bytes()).hexdigest()
        if finished.exists():
            rec=json.loads(finished.read_text())
            assert rec['inventory_sha256']==manifest_hash and outfile.exists()
            continue
        width={'clip':512,'dino':384}.get(args.alias,1)
        result=np.lib.format.open_memmap(outfile,mode='w+',dtype='float32',shape=(len(rows),width))
        result[:]=np.nan
        start=time.perf_counter()
        with ZipFile(CACHE/'official.zip') as z,ThreadPoolExecutor(max_workers=4) as pool:
            def prepare(i):
                r=rows[i]
                with Image.open(io.BytesIO(z.read(r['path']))) as raw:
                    im=image_view(raw.convert('RGB'),view,boxes.get(r['path']))
                    return transform(im,spec)
            selected=[i for i,r in enumerate(rows) if view=='whole' or boxes[r['path']] is not None]
            for step in range(0,len(selected),args.batch):
                ids=selected[step:step+args.batch]
                x=torch.stack(list(pool.map(prepare,ids))).to(args.device)
                batch=infer(model,args.alias,x,cfg).float().cpu().numpy()
                assert batch.shape==(len(ids),width) and np.isfinite(batch).all()
                result[ids]=batch
                if step%(args.batch*64)==0:print(stem,step,len(selected),flush=True)
        result.flush()
        info=dict(inventory_sha256=manifest_hash,attempts=len(rows),scored=len(selected),batch=args.batch,device=args.device,
                  dtype='float32',elapsed_seconds=time.perf_counter()-start,peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  mps_driver_bytes=torch.mps.driver_allocated_memory() if args.device=='mps' else None,
                  processor=spec,id2label=cfg.id2label)
        finished.write_text(json.dumps(info,indent=2)+'\n')

if __name__=='__main__':main()
