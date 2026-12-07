"""Paired measurement on a fixed validation panel and repository identity controls."""
import csv
import hashlib
import io
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import torch
import torch.nn.functional as F
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
os.environ["HF_HUB_OFFLINE"]=os.environ["TRANSFORMERS_OFFLINE"]="1"
from detector_runtime import THRESHOLD, community_model, incumbent_pipeline, screen_image
from face_utils import analyze_face, facenet, get_embedding
from corruptions import LEVELS, SEED, apply

OUT=ROOT/"results/robustness"
N_PER_CLASS=64
BATCH=8
SAMPLES=("enroll.png","enroll2.png","enroll3.png","probe.png")


def load_panel():
    with (ROOT/"results/development/inventory.csv").open() as f:
        eligible=[r for r in csv.DictReader(f) if r["role"]=="comparison"]
    def order(row):
        return hashlib.sha256(f"{SEED}/{row['sha256']}".encode()).digest()
    selected=[r for label in ("0","1") for r in sorted((r for r in eligible if r["label"]==label),key=order)[:N_PER_CLASS]]
    panel=[]
    with ZipFile(ROOT/".runtime/development/official.zip") as z:
        for r in selected:
            data=z.read(r["path"])
            assert hashlib.sha256(data).hexdigest()==r["sha256"]
            panel.append((r["sha256"],"comparison",int(r["label"]),Image.open(io.BytesIO(data)).convert("RGB")))
    for name in SAMPLES:
        data=(ROOT/"samples"/name).read_bytes()
        panel.append((hashlib.sha256(data).hexdigest(),name,None,Image.open(io.BytesIO(data)).convert("RGB")))
    return panel


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True,parents=True)
    panel=load_panel()
    reference=F.normalize(torch.stack([get_embedding(analyze_face(im)[0]) for _,name,_,im in panel
                                       if name in SAMPLES[:3]]).mean(dim=0),dim=0)
    processor,community,device=community_model()
    fallback=incumbent_pipeline()
    incumbent=deepcopy(fallback.model).eval().to(device)
    fake_index=next(k for k,v in incumbent.config.id2label.items() if v.lower()=="deepfake")
    conditions=[("clean",0)]+[(f,i) for f in LEVELS for i in (1,2,3)]
    config=dict(seed=SEED,count_per_class=N_PER_CLASS,levels=LEVELS,device=device,batch=BATCH,
                community_raw_threshold=THRESHOLD,incumbent_probability_threshold=.5,
                cosine_threshold=.6,face_confidence=.95,selection="comparison; lowest SHA256(seed/source SHA256) within each class",
                identity_controls=list(SAMPLES),conditions=len(conditions))
    (OUT/"protocol.json").write_text(json.dumps(config,indent=2)+"\n")
    fields=["source_sha256","panel","label","family","severity","localized","community_logit","incumbent_crop_score","cosine",
            "community_verdict","incumbent_verdict"]
    partial=OUT/"paired.csv.part"
    with partial.open("w",newline="") as handle:
        w=csv.DictWriter(handle,fieldnames=fields)
        w.writeheader()
        for family,severity in conditions:
            for start in range(0,len(panel),BATCH):
                group=panel[start:start+BATCH]
                images=[apply(im,source,family,severity) for source,_,_,im in group]
                logits=community(pixel_values=processor(images=images,return_tensors="pt").pixel_values.to(device)).logits[:,0].cpu().tolist()
                faces=[]; crops=[]; positions=[]
                for i,im in enumerate(images):
                    try:
                        face,crop,_=analyze_face(im)
                    except ValueError as e:
                        if str(e)!="expected exactly one face in the photo":raise
                        continue
                    positions.append(i);faces.append(face);crops.append(crop)
                scores={}; cos={}
                if faces:
                    pixels=fallback.image_processor(images=crops,return_tensors="pt").pixel_values.to(device)
                    scores=dict(zip(positions,incumbent(pixel_values=pixels).logits.softmax(dim=1)[:,fake_index].cpu().tolist()))
                    cos=dict(zip(positions,F.cosine_similarity(facenet(torch.stack(faces)),reference[None],dim=1).tolist()))
                for i,(source,name,label,im) in enumerate(group):
                    if family=="clean" and i==0 and i in positions:
                        crop=crops[positions.index(i)]
                        for mode,batch_score,limit in (("community",logits[i],THRESHOLD),("incumbent",scores[i],.5)):
                            scalar=screen_image(im,crop,mode)
                            assert abs(scalar.score-batch_score)<.002 and scalar.rejected==(batch_score>=limit)
                    def verdict(flagged):
                        if i not in cos:return "localization"
                        if flagged:return "synthetic_screen"
                        return "accepted" if cos[i]>=.6 else "identity"
                    w.writerow(dict(source_sha256=source,panel=name,label=label,family=family,severity=severity,localized=int(i in cos),
                                    community_logit=logits[i],incumbent_crop_score=scores.get(i),cosine=cos.get(i),
                                    community_verdict=verdict(logits[i]>=THRESHOLD),incumbent_verdict=verdict(scores.get(i,0)>=.5)))
            handle.flush()
            print(family,severity,flush=True)
    partial.replace(OUT/"paired.csv")


if __name__=="__main__":
    main()
