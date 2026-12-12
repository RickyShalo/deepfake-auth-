"""Intact vs paired low-pass control with identical receptive fields and weights."""
import json
import os
import sys
import resource
from hashlib import sha256
from time import perf_counter
from collections import defaultdict

import cv2
import numpy as np
import torch
from torchvision.models import mobilenet_v3_small
from torch.nn.functional import adaptive_avg_pool2d

from .sense import ROOT, CENTERS, frames, warp, hist, unit

WEIGHT="047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"
SIZES=(160,224,384,512)
KEYS=("early","mid","last")


class Encoder:
    def __init__(self,root,device="cpu"):
        path=root/"models"/"mobilenet.pth"
        if sha256(path.read_bytes()).hexdigest()!=WEIGHT:
            raise ValueError("weight mismatch")
        model=mobilenet_v3_small(weights=None)
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        self.model=model.features.eval().to(device)
        self.device=device
        self.shapes={}

    @torch.no_grad()
    def encode(self,images):
        # No torchvision resize or center crop. Color conversion is the only reordering.
        x=torch.from_numpy(np.stack(images)[...,::-1].copy()).permute(0,3,1,2).float()/255
        x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
        n=images[0].shape[0]
        assert x.shape==(len(images),3,n,n)
        x=x.to(self.device)
        record=[list(x.shape[1:])]
        out=[]
        for k,layer in enumerate(self.model):
            x=layer(x)
            if k in (3,8,12):
                record.append(list(x.shape[1:]))
                out.append(adaptive_avg_pool2d(x.cpu(),2).flatten(1))
        self.shapes[n]=record
        return [unit(f.cpu().numpy()) for f in out]


def low(h):
    return cv2.resize(cv2.resize(h,(112,112),interpolation=cv2.INTER_AREA),
                      h.shape[1::-1],interpolation=cv2.INTER_LINEAR)


def scene(image):
    """Whole-frame luminance/color and edge summaries. No face alignment."""
    y=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    channels=cv2.meanStdDev(image)
    return unit(np.r_[channels[0].ravel(),channels[1].ravel(),hist(image)*128,
                      cv2.resize(y,(8,8),interpolation=cv2.INTER_AREA).ravel()])


def reduced_regions(image,m):
    # Only the reference low-pass rendering differs. Match physical patch bounds and n.
    n=max(4,round(26/np.linalg.norm(m[0,:2])))
    overview=warp(image,m,112)
    return np.stack([hist(warp(overview,np.eye(2,3),n,c,26)) for c in CENTERS])


def loaded(root,name):
    with np.load(root/(name+".npz")) as f:
        mat=f["mat"]
        nr=f["ref"].shape[1]
        nt=f["x"].shape[2]
    if name=="ndsu":
        from .external import observations
        source=observations(root)
    else:
        source=frames(root,name)
    for (i,j,k),image in source:
        if name=="visit" and j and k not in (0,8,16):
            continue
        pos=i,(k if j==0 else nr+(j-1)*nt+k)
        if image is not None:
            yield pos,image,mat[pos]


def measure(root,name,device):
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    start=perf_counter()
    net=Encoder(root,device)
    with np.load(root/(name+".npz")) as f:
        shape=f["mat"].shape[:2]
    data={}
    timings=defaultdict(list)
    batches=defaultdict(list)
    def put(key,pos,f):
        if key not in data:
            data[key]=np.full((*shape,*f.shape),np.nan,"f")
        data[key][pos]=f
    def flush(n):
        rows=batches[n]
        before=perf_counter()
        values=net.encode([r[2] for r in rows])
        timings["encode"+str(n)].append([(perf_counter()-before)*1000,len(rows)])
        for k,features in zip(KEYS,values):
            for (tag,pos,_),a in zip(rows,features):
                put(tag+"_"+k,pos,a)
        rows.clear()
    def feed(n,key,pos,img):
        batches[n].append((key,pos,img))
        if len(batches[n])>=12 or n not in SIZES:
            flush(n)
    for index,(pos,image,m) in enumerate(loaded(root,name)):
        put("scene",pos,scene(image))
        if not np.isfinite(m).all():
            continue
        inv=cv2.invertAffineTransform(m)
        poly=cv2.transform(np.float32([[[0,0],[112,0],[112,112],[0,112]]]),inv)[0]
        mask=np.zeros(image.shape[:2],"uint8")
        cv2.fillConvexPoly(mask,poly.round().astype('i'),1)
        remove=image.copy()
        remove[mask>0]=127
        put("outside",pos,scene(remove))
        remove=image.copy()
        remove[mask==0]=127
        put("inside",pos,scene(remove))
        put("lowpatch",pos,reduced_regions(image,m))
        for n in SIZES:
            t=perf_counter()
            h=warp(image,m,n)
            timings["align"+str(n)].append([(perf_counter()-t)*1000,1])
            feed(n,f"H{n}",pos,h)
            feed(n,f"L{n}",pos,low(h))
        for key,side,shift in (("shift",112,3),("wide",128,0)):
            feed(224,key,pos,warp(image,m,224,side=side,shift=shift))
        # Variable resolution control, at least 32 per side for the strided encoder.
        n=max(32,round(112/np.linalg.norm(m[0,:2])))
        put("side",pos,np.array([n]))
        feed(n,"native",pos,warp(image,m,n))
    for n in batches:
        if batches[n]:
            flush(n)
    report={}
    for n in SIZES:
        for key in ("encode","align"):
            v=np.array(timings[key+str(n)])
            report[key+str(n)]=dict(mean_ms=float(v[:,0].sum()/v[:,1].sum()),count=int(v[:,1].sum()))
    np.savez(root/(name+"-large.npz"),**data)
    return dict(name=name,device=device,total_s=perf_counter()-start,
                measured=int(np.isfinite(data["H224_last"][...,0]).sum()),
                shapes={n:net.shapes[n] for n in SIZES},cost=report,
                native_sides=np.percentile(data["side"][np.isfinite(data["side"])],[0,50,100]).tolist(),
                peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)


if __name__=="__main__":
    os.umask(0o077)
    for name in sys.argv[2:]:
        res=measure(ROOT,name,sys.argv[1])
        (ROOT/(name+"-large.json")).write_text(json.dumps(res,indent=2))
        print(name,res["measured"],res["total_s"],flush=True)
