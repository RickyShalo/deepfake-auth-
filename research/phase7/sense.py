"""Source-only measurements. No enrollment changes or application import."""
from pathlib import Path
import os
import json
import sys
import tarfile
from hashlib import sha256
from time import perf_counter
from collections import Counter

import cv2
import numpy as np
from research.phase6.observe import Sensor, unit, DIM
from research.phase6.sources import prepare_returns, stream

ROOT = Path(".runtime/phase7")
EYES = np.array([[38.2946,51.6963], [73.5318,51.5014], [56.0252,71.7366],
                 [41.5493,92.3655], [70.7299,92.2041]])
CENTERS = np.array([[38,47],[74,47],[56,69],[56,90],[31,72],[81,72]])
MAPS = ["onnx_node!conv_"+str(i)+"_relu" for i in (4,6,12)] + ["onnx_node!bn1"]
EDGES = [56,112,160,224,384]
NAMES = ("width","height","eyes","scale112","sharp","noise","gray","clip","block","cx","cy","motion")
SCHEDULE = {"walk":(13,4,32),"visit":(21,2,26),"lamps":(54,2,1)}


def geometry(face):
    """Least-squares similarity into the same canonical coordinate frame."""
    points=face[4:14].reshape(5,2)
    x,y=points.T
    a=np.zeros((10,4))
    a[::2]=np.array([x,-y,np.ones(5),np.zeros(5)]).T
    a[1::2]=np.array([y,x,np.zeros(5),np.ones(5)]).T
    u,v,s,t=np.linalg.lstsq(a,EYES.ravel(),rcond=None)[0]
    return np.array([[u,-v,s],[v,u,t]])


def warp(image,m,n,center=(56,56),side=112,shift=0):
    """Single source transform with low-pass prefilter when the target shrinks."""
    a=m.copy()
    a[:,2]+=side/2-np.array(center)+[shift,0]
    a*=n/side
    scale=np.linalg.norm(a[0,:2])
    if scale<.95:
        sigma=.5*np.sqrt(scale**-2-1)
        image=cv2.GaussianBlur(image,(0,0),sigma)
    return cv2.warpAffine(image,a,(n,n),flags=cv2.INTER_LINEAR)


def hist(p):
    """Four by four cells of unsigned gradient orientation, 128 numbers."""
    p=cv2.cvtColor(p,cv2.COLOR_BGR2GRAY)
    x=cv2.Sobel(p,cv2.CV_32F,1,0)
    y=cv2.Sobel(p,cv2.CV_32F,0,1)
    mag,ang=cv2.cartToPolar(x,y)
    cell,column=[np.arange(n)*4//n for n in p.shape]
    idx=8*(4*cell[:,None]+column)+(ang*(8/np.pi)).astype(int)%8
    v=np.bincount(idx.ravel(),weights=mag.ravel(),minlength=128)
    return unit(np.sqrt(v+1e-9)).astype('f')


def patches(image,m):
    # Sample directly at approximately one output pixel per source pixel.
    n=max(4,round(26/np.linalg.norm(m[0,:2])))
    return np.stack([hist(warp(image,m,n,c,26)) for c in CENTERS])


def properties(image,face,m):
    x,y,w,h=face[:4]
    a,b,c,d=max(0,int(x)),max(0,int(y)),min(image.shape[1],int(x+w)),min(image.shape[0],int(y+h))
    crop=image[b:d,a:c]
    metrics=[np.nan]*5
    if min(crop.shape[:2])>=10:
        g=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY).astype('f')
        lap=cv2.Laplacian(g,cv2.CV_32F)
        diff=abs(np.diff(g,axis=1))
        boundary=np.arange(a+1,c)%8==0
        block=diff[:,boundary].mean()-diff[:,~boundary].mean()
        metrics=[lap.std(),np.median(abs(lap))/.67449/np.sqrt(20),g.mean(),((g<5)|(g>250)).mean(),block]
    return np.array([w,h,np.linalg.norm(face[4:6]-face[6:8]),np.linalg.norm(m[0,:2]),
                     *metrics,x+w/2,y+h/2,np.nan])


class Measure(Sensor):
    def locate(self,image):
        self.face,status=super().locate(image)
        return self.face,status

    def read_all(self,image):
        state,x,crop=self.read(image)
        if state!="ok":
            return state,None
        m=geometry(self.face)
        maps=self.net.forward(MAPS)
        assert [z.shape for z in maps]==[(1,128,56,56),(1,256,28,28),(1,512,14,14),(1,1024,7,7)]
        early=np.stack([maps[0][0,:,y-5:y+5,u-5:u+5].mean((1,2)) for u,y in CENTERS//2])
        regions=np.concatenate((patches(image,m),unit(early))).astype('f')
        if not np.isfinite(regions).all() or (np.linalg.norm(regions,axis=1)<.999).any():
            return "invalid_region",None
        summaries=[unit(np.concatenate([q.mean((2,3)).ravel()
                         for strip in np.array_split(a,4,axis=2)
                         for q in np.array_split(strip,4,axis=3)])) for a in maps]
        return state,(x,regions,m,properties(image,self.face,m),summaries)


def frames(root,name):
    """Yield (person, series, slot), native BGR. Reference is series zero."""
    if name=="lamps":
        from research.phase6_lamps.check import PHOTOS,PINS,roster
        if sha256(PHOTOS.read_bytes()).hexdigest()!=PINS[PHOTOS]:
            raise ValueError("wrong camera archive")
        with tarfile.open(PHOTOS) as archive:
            selected=roster(archive)
            for i in range(54):
                for j in range(3):
                    item=selected.get((i,j))
                    yield (i,j,0),None if item is None else cv2.imdecode(
                        np.frombuffer(archive.extractfile(item[1]).read(),np.uint8),1)
    elif name in ("walk","visit"):
        for key,ims,_,_ in stream(root,"train" if name=="walk" else "return"):
            i=int(key[:2])
            j=0 if key.endswith('ref') else int(key[-1])
            positions=(0,8,16) if name=="visit" and j==0 else range(len(ims))
            for k,t in enumerate(positions):
                yield (i,j,k),ims[t]
    else:
        raise ValueError("no other populations")


def stage(root):
    # The source reader authenticates the publisher inventory and each training blob.
    import shutil
    from research.phase6.sources import inventory,roles
    old=Path(".runtime/phase6")
    shutil.copyfile(old/"tree.json",root/"tree.json")
    files=inventory(root)
    split=roles(files)
    (root/"original").mkdir(exist_ok=True)
    for (person,kind,num),entry in files.items():
        if split[person]=="train" and ((kind=="photo" and num in [23,33,43]) or (kind=="walk1" and num<=4)):
            file=entry["sha"]
            shutil.copyfile(old/"original"/file,root/"original"/file)
    prepare_returns(Path(".runtime/perceptual/vidtimit/zenodo-record.json"),
                    Path(".runtime/view_memory/archives"),root)


def extract(root,name):
    start=perf_counter()
    cv2.setNumThreads(2)
    sensor=Measure(root/"models")
    n,b,t=SCHEDULE[name]
    nr=1 if name=="lamps" else 3
    counts=[Counter(),Counter()]
    dims=[Counter(),Counter()]
    shape=(n,nr+b*t)
    def blank(*s):
        return np.full((*shape,*s),np.nan,'f')
    x=blank(DIM)
    e=blank(12,128)
    meta=blank(len(NAMES))
    mat=blank(2,3)
    grid=[blank(k) for k in (2048,4096,8192,16384)]
    seen=set()
    hashes=set()
    for (i,j,k),image in frames(root,name):
        pos=i,(k if j==0 else nr+(j-1)*t+k)
        assert pos not in seen
        seen.add(pos)
        r=int(j>0)
        if image is None:
            counts[r]['decode']+=1
            continue
        dims[r][str(image.shape[:2][::-1])]+=1
        h=sha256(image.tobytes()).digest()
        if h in hashes:
            counts[r]['duplicate']+=1
            continue
        hashes.add(h)
        status,result=sensor.read_all(image)
        counts[r][status]+=1
        if result is not None:
            x[pos],e[pos],mat[pos],meta[pos],layers=result
            if k>0 and j and name!="lamps":
                meta[pos][-1]=np.linalg.norm(meta[pos][9:11]-meta[i,pos[1]-1,9:11])
            for z,val in zip(grid,layers):
                z[pos]=val
    assert len(seen)==n*(nr+b*t)
    bundle=dict(x=x[:,nr:].reshape(n,b,t,DIM),ref=x[:,:nr],extra=e[:,nr:].reshape(n,b,t,12,128),
                refextra=e[:,:nr],meta=meta,mat=mat,**{f"grid{v}":z for v,z in zip((56,28,14,7),grid)})
    np.savez(root/(name+".npz"),**bundle)
    print(json.dumps(dict(roles=["ref","probe"],counts=counts,dimensions=dims,seconds=perf_counter()-start,
                          people=n,slots=len(seen)),indent=2))


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1]=="stage":
        stage(ROOT)
    else:
        extract(ROOT,sys.argv[1])
