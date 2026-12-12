"""Private, resumable measurements of an already scheduled development panel."""
from hashlib import sha256
from io import BytesIO
import os
import resource
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch

from research.milestone.corruptions import apply, as_rgb, resample, SEED
from research.phase6_origin.extract import encoders
from research.readout.pixels import batch_features, original_bytes
from .design import BRANCHES, N, ROOT, VIEWS, WORK, dev, digest, roster

PATCH = (56,56,200,200)
BLOCK = 8


def views(im, key):
    if im.size != (256,256) or im.mode != "RGB":
        raise ValueError("source dimensions or mode")
    first = apply(im,key,"dim_capture",3)
    second = apply(im,"repeat/"+key,"dim_capture",3)
    seed = int.from_bytes(sha256(f"{SEED}/{key}/dim_capture".encode()).digest()[:8],"big")
    noise = np.random.default_rng(seed).normal(0, 12, (256,256,3))
    ref = np.asarray(ImageEnhance.Brightness(im).enhance(.60).filter(ImageFilter.GaussianBlur(1.6)))
    if first.tobytes() != as_rgb(ref+noise).tobytes():
        raise ValueError("intervention drift")
    high = [im, apply(im,key,"jpeg",3), first, second, as_rgb(ref+noise/np.sqrt(2))]
    low = [resample(v,112/256) for v in high]
    out = []
    for a in (high,low):
        mean = as_rgb((np.asarray(a[2],float)+np.asarray(a[3]))/2)
        out.extend([*a[:4],mean,a[4]])
        out.extend(v.crop(PATCH) for v in a[:3])
    return out


def decode(archive, record):
    with Image.open(BytesIO(original_bytes(archive, record))) as im:
        if im.format!="JPEG" or im.mode!="RGB" or im.size!=(256,256):
            raise ValueError("unexpected frame")
        return im.convert("RGB")


def recon(image, codec):
    x = torch.from_numpy(np.array(image)).permute(2,0,1)[None].float()/255
    z = codec.decoder(codec.encoder(x)).clamp(0,1)
    return as_rgb(z[0].permute(1,2,0).numpy()*255)


def schedule():
    order, pool = roster()
    x, y = dev(order,pool)["calibration"]
    cases = [(h,"cal",v) for h,v,k in zip(order["calibration"],x,y,strict=True) if k==0]
    with np.load(ROOT/".runtime/phase6_origin/measurements.npz") as old:
        if (str(old["digest"])!=digest(order["sample"]) or
                old["branches"].tolist()!=["original","bicubic","taesd","taef1","stylegan"] or
                old["chains"].tolist()!=["clean","jpeg60","dim_capture/3"]):
            raise ValueError("6B mismatch")
        x = old["x"]
        if x.shape != (N,5,3,1160) or not np.isfinite(x).all():
            raise ValueError("6B cache")
    for i,h in enumerate(order["sample"][:N]):
        for name,b in zip(BRANCHES,(0,2,3,4),strict=True):
            parent = order["sample"][i+N] if b==4 else h
            cases.append((parent,name,x[i,b]))
    return cases,pool


def block_key(cases):
    return digest([h+name for h,name,_ in cases]+VIEWS)


@torch.inference_mode()
def main():
    os.umask(0o077)
    torch.set_num_threads(2)
    WORK.mkdir(parents=True,mode=0o700,exist_ok=True)
    cases,pool = schedule()
    print("Scheduled",len(cases),block_key(cases),flush=True)
    from detector_runtime import community_model
    codecs = dict(zip(BRANCHES[1:3],encoders(),strict=True))
    processor,model,device = community_model()
    if device != "cpu":
        raise ValueError("CPU required for parity")
    shape = processor(images=Image.new("RGB",(256,256)), return_tensors="pt").pixel_values.shape
    if tuple(shape) != (1,3,384,384) or model.config.patch_size!=16:
        raise ValueError("unrecognized preprocessing")
    start = perf_counter()
    with ZipFile(ROOT/".runtime/development/official.zip") as archive:
        for i in range(0,len(cases),BLOCK):
            path = WORK/f"block-{i:03d}.npz"
            subset = cases[i:i+BLOCK]
            key = block_key(subset)
            if path.exists():
                with np.load(path) as d:
                    if str(d["digest"])!=key or not np.isfinite(d["x"]).all():
                        raise ValueError("stale block")
                continue
            t0 = perf_counter()
            rows = []
            for h,name,old in subset:
                im = decode(archive,pool[h])
                if name in codecs:
                    im = recon(im,codecs[name])
                rows.append(views(im,h))
            timing = [perf_counter()-t0]
            base = np.stack([old for _,_,old in subset])
            full = []
            parity = []
            for j,frames in enumerate(zip(*rows,strict=True)):
                if j<3 and i not in (0,256):
                    full.append(base[:,j])
                    timing.append(0.)
                    continue
                t1 = perf_counter()
                x = batch_features(list(frames),processor,model)
                timing.append(perf_counter()-t1)
                if j<3:
                    parity.append(abs(x-base[:,j]).max())
                    np.testing.assert_allclose(x,base[:,j],atol=.002,rtol=0)
                    x = base[:,j]
                full.append(x)
            a = np.stack(full,axis=1)
            if a.shape!=(BLOCK,len(VIEWS),1160) or not np.isfinite(a).all():
                raise ValueError("technical measurement failure")
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp,x=a,digest=key,timing=timing,parity=parity,
                     rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            os.replace(tmp,path)
            print(i+BLOCK,round(perf_counter()-start,2),parity,flush=True)


if __name__=="__main__":
    main()
