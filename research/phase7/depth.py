"""Delay spatial reduction inside SFace while keeping the projection and weights."""
from hashlib import sha256
import json
import os
from time import perf_counter
import sys
import numpy as np
import torch
from torch.nn import functional as F
import cv2
from .sense import ROOT, warp, unit
from .scales import loaded, low, SIZES
from research.phase6.observe import LOCK

STAGES={"conv_4_relu":56,"conv_6_relu":28,"conv_12_relu":14,"bn1":7}


class FaceEncoder:
    def __init__(self,device,root=ROOT):
        import onnx
        path=next((root/"models").glob("face_recognition_*.onnx"))
        if sha256(path.read_bytes()).hexdigest()!=LOCK[path.name]:
            raise ValueError("wrong pretrained graph")
        graph=onnx.load(str(path)).graph
        weights={v.name:torch.tensor(onnx.numpy_helper.to_array(v),device=device) for v in graph.initializer}
        self.device=device
        self.chain=[]
        last=graph.input[0].name
        for node in graph.node:
            assert node.input[0]==last
            last=node.output[0]
            props={a.name:onnx.helper.get_attribute_value(a) for a in node.attribute}
            self.chain.append((node.op_type,last,[weights[k] for k in node.input[1:]],props))
        assert last=="fc1"

    @torch.no_grad()
    def __call__(self,images,level):
        x=torch.from_numpy(np.stack(images)[...,::-1].copy()).permute(0,3,1,2).float().to(self.device)
        before=None
        for op,name,w,a in self.chain:
            if op=="Conv":
                x=F.conv2d(x,*w,stride=a["strides"],padding=a["pads"][:2],groups=a["group"])
            elif op=="PRelu":
                x=F.prelu(x,w[0].flatten())
            elif op=="BatchNormalization":
                x=F.batch_norm(x,w[2],w[3],w[0],w[1],eps=a["epsilon"])
            elif op=="Sub":
                x=x-w[0]
            elif op=="Mul":
                x=x*w[0]
            elif op=="Flatten":
                x=x.flatten(1)
                assert x.shape[1]==50176
            elif op=="Gemm":
                x=F.linear(x,*w)
            elif op!="Dropout":
                raise ValueError(op)
            if name==level:
                target=STAGES[name]
                before=list(x.shape[1:])
                if x.shape[-1]==2*target:
                    x=F.avg_pool2d(x,2)
                elif x.shape[-1]!=target:
                    x=F.adaptive_avg_pool2d(x.cpu(),target).to(self.device)
        assert before
        return unit(x.cpu().numpy()),before


def run(name,net):
    start=perf_counter()
    with np.load(ROOT/(name+".npz")) as f:
        shape=f["mat"].shape[:2]
    out={}
    timing={}
    batches={}
    def flush(key):
        batch=batches[key]
        n,level=key
        t=perf_counter()
        z,shape_in=net([b[0] for b in batch],level)
        r=timing.setdefault(str(n)+"_"+level,dict(shape=shape_in,seconds=0,count=0,after=STAGES[level]))
        r["seconds"]+=perf_counter()-t
        r["count"]+=len(z)
        for (_,tag,pos),v in zip(batch,z):
            if tag not in out:
                out[tag]=np.full((*shape,128),np.nan,'f')
            out[tag][pos]=v
        batch.clear()
    def feed(tag,img,pos,level="conv_4_relu"):
        key=len(img),level
        group=batches.setdefault(key,[])
        group.append((img,tag,pos))
        if len(group)>=8:
            flush(key)
    for pos,image,m in loaded(ROOT,name):
        if not np.isfinite(m).all():
            continue
        feed("112",warp(image,m,112),pos)
        for n in SIZES:
            h=warp(image,m,n)
            l=low(h)
            for level in STAGES if n==224 else ["conv_4_relu"]:
                for tag,img in (("H",h),("L",l)):
                    feed(tag+str(n)+"_"+str(STAGES[level]),img,pos,level)
        for tag,img in (("shift",warp(image,m,224,shift=3)),):
            feed(tag,img,pos)
            feed(tag+"_low",low(img),pos)
    for key,batch in batches.items():
        if batch:
            flush(key)
    for d in timing.values():
        d["mean_ms"]=1000*d["seconds"]/d["count"]
    np.savez(ROOT/(name+"-depth.npz"),**out)
    return dict(timing=timing,total_s=perf_counter()-start)


def parity(net):
    from research.phase6.observe import Sensor
    cv=Sensor(ROOT/"models")
    imgs=[]
    old=[]
    for pos,image,m in loaded(ROOT,"lamps"):
        if len(imgs)>=8:
            break
        img=warp(image,m,112)
        imgs.append(img)
        cv.net.setInput(cv2.dnn.blobFromImage(img,swapRB=True))
        old.append(unit(cv.net.forward("fc1").ravel()))
    same=net(imgs,"conv_4_relu")[0]
    diff=float(np.abs(same-old).max())
    assert diff<1e-4,diff
    return dict(reference="same 112 pixels, OpenCV",n=len(imgs),max_abs=diff)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    net=FaceEncoder(sys.argv[1])
    check=parity(net)
    print(check,flush=True)
    for name in sys.argv[2:]:
        report=dict(device=net.device,parity=check,**run(name,net))
        (ROOT/(name+"-depth.json")).write_text(json.dumps(report,indent=2))
        print(name,report["total_s"],flush=True)
