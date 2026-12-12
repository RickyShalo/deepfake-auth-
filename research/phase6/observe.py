"""Independent measurements from original full frames, one read per position."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import os
import sys

import cv2
import numpy as np

from .sources import stream

LOCK = {"face_detection_yunet_2023mar.onnx":"8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "face_recognition_sface_2021dec.onnx":"0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"}
D = 128
PATCH = 1024
TILES = 9
# Coordinates include the embedding, map, then measured quality, pose proxy, center, size,
# confidence, raw descriptor norm, aligned contrast and edge energy.
DIM = D + TILES*PATCH + 9


def unit(v):
    return v/np.maximum(1e-10,np.linalg.norm(v,axis=-1,keepdims=True))


class Sensor:
    def __init__(self, folder):
        paths = []
        for name,digest in LOCK.items():
            path = folder/name
            if sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError("wrong independent weights")
            paths.append(str(path))
        self.det = cv2.FaceDetectorYN.create(paths[0],"",(320,320),.55)
        self.align = cv2.FaceRecognizerSF.create(paths[1],"")
        self.net = cv2.dnn.readNet(paths[1])
        self.times = []

    def locate(self, image):
        # Full frame, small-face sampling policy chosen on training cameras.
        scale = 2 if image.shape[1]<=400 else 1
        larger = cv2.resize(image,None,fx=scale,fy=scale) if scale>1 else image
        self.det.setInputSize(larger.shape[1::-1])
        faces = self.det.detect(larger)[1]
        if faces is None or len(faces)==0:
            return None,"absent"
        if len(faces)!=1:
            return None,"ambiguous"
        face = faces[0].copy()
        face[:-1] /= scale
        if not np.isfinite(face).all() or min(face[2:4])<=0 or np.linalg.norm(face[4:6]-face[6:8])<1:
            return None,"geometry"
        return face,"ok"

    def read(self,image):
        start = perf_counter()
        face,status = self.locate(image)
        if face is None:
            self.times.append((perf_counter()-start,0.))
            return status,None,None
        crop = self.align.alignCrop(image,face)
        ready = perf_counter()
        self.net.setInput(cv2.dnn.blobFromImage(crop,swapRB=True))
        vector, spatial = self.net.forward(["fc1","onnx_node!bn1"])
        norm = np.linalg.norm(vector)
        # Overlapping regions retain adjacency. No flattening across the whole face.
        tiles = np.stack([spatial[0,:,i:i+3,j:j+3].mean((1,2)) for i in (0,2,4) for j in (0,2,4)])
        x,y,w,h = face[:4]
        dims = image.shape[1::-1]
        yaw = (face[8]-(face[4]+face[6])/2)/np.linalg.norm(face[4:6]-face[6:8])
        grey = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        contrast = grey.std()
        edge = cv2.Laplacian(grey,cv2.CV_32F).std()
        q = np.clip((face[-1]-.45)*2, .1,1)*min(w/64,1)*min(contrast/32,1)
        aux = [q,yaw,(x+w/2)/dims[0],(y+h/2)/dims[1],w/dims[0],face[-1],norm,contrast,edge]
        row = np.concatenate([unit(vector).ravel(),unit(tiles).ravel(),aux]).astype("f")
        self.times.append((ready-start,perf_counter()-ready))
        if not np.isfinite(row).all() or norm<=0:
            return "invalid",None,None
        return "ok",row,cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)


def extract(root,role):
    os.umask(0o077)
    cv2.setNumThreads(2)
    start = perf_counter()
    sensor = Sensor(root/"models")
    cold = perf_counter()-start
    raw = root/"raw"/role
    obs = root/"features"/role
    for folder in (raw,obs):
        folder.mkdir(exist_ok=True,parents=True)
    counts = {}
    rates = Counter()
    # Suppress repeats within a stream only. Audit other coincidences separately.
    for name,frames,fps,gap in stream(root,role):
        seen = set()
        key = name[3:-1] if fps else name[3:]
        stages = counts.setdefault(key,Counter())
        if fps:
            rates[str(fps)] += 1
        n = len(frames)
        dims = next((a.shape for a in frames if a is not None), (288,352,3))
        images = np.zeros((n,*dims),"uint8")
        aligned = np.zeros((n,112,112,3),"uint8")
        features = np.full((n,DIM),np.nan,"f")
        present = np.zeros(n,bool)
        hashes = []
        for i,image in enumerate(frames):
            if image is None:
                stages["decode"]+=1
                hashes.append("")
                continue
            fingerprint = sha256(image.tobytes()).hexdigest()
            hashes.append(fingerprint)
            if fingerprint in seen:
                stages["duplicate"]+=1
                continue
            seen.add(fingerprint)
            images[i]=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
            present[i]=True
            status,val,view = sensor.read(image)
            stages[status]+=1
            if val is not None:
                features[i],aligned[i]=val,view
        np.savez(raw/name,images=images,present=present,aligned=aligned)
        np.savez(obs/name,x=features,hashes=hashes)
    t=np.array(sensor.times)*1000
    receipt=dict(counts=counts,fps=rates,cold_s=cold,total_s=perf_counter()-start,
                 measured_frames=len(t),first_ms=t[0].tolist(),
                 localization_ms_p50_95=np.percentile(t[:,0],[50,95]).tolist(),
                 representation_ms_p50_95=np.percentile(t[t[:,1]>0,1],[50,95]).tolist(),
                 complete_ms_p50_95=np.percentile(t.sum(1),[50,95]).tolist())
    (obs/"receipt.json").write_text(json.dumps(receipt,indent=2))
    print(role,receipt,flush=True)


if __name__=="__main__":
    for role in sys.argv[2:]:
        extract(Path(sys.argv[1]),role)
