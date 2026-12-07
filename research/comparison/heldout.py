"""Pair both frozen detectors on the previously observed official test and external sets."""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image

from compare import ROOT, OUT, read, summarize, write_csv

sys.path.insert(0, str(ROOT))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
from detector_runtime import community_model, incumbent_pipeline


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu","mps"], default="cpu")
    args = parser.parse_args()
    os.environ["DFA_DEVICE"] = args.device
    torch.set_num_threads(4)
    processor, model, device = community_model()
    fallback = incumbent_pipeline()
    incumbent = fallback.model.eval().to(device)
    assert incumbent.config.id2label == {0:"Realism",1:"Deepfake"}
    from face_utils import analyze_face
    results = {}
    for split in ("external","official"):
        if split == "external":
            rows = [dict(path=r["path"],sha256=r["sha256"],label=int(r["label"]),source=r["source"])
                    for r in read(ROOT/"results/development/external-inventory.csv") if r["eligible"]=="True"]
            archive = ROOT/".runtime/development/external.zip"
            expected = json.loads((ROOT/"results/development/external-sources.json").read_text())["guest_and_host_sha256"]
        else:
            rows = [dict(path=r["image"],sha256=r["sha256"],label=int(r["actual"]),source="Kaggle",
                         main=float(r["crop_score"]) if r["crop_score"] else None, original_1000=bool(r["legacy_image"]))
                    for r in read(ROOT/"results/validation/predictions.csv")]
            archive = ROOT/".runtime/benchmark/verified-inputs.zip"
            expected = json.loads((ROOT/"results/validation/dataset.json").read_text())["bundle_sha256_this_run"]
        assert digest(archive) == expected
        with ZipFile(archive) as z:
            for start in range(0,len(rows),16):
                group = rows[start:start+16]
                images = []
                for row in group:
                    data = z.read(row["path"])
                    assert hashlib.sha256(data).hexdigest() == row["sha256"]
                    images.append(Image.open(io.BytesIO(data)).convert("RGB"))
                scores = model(pixel_values=processor(images=images,return_tensors="pt").pixel_values.to(device)).logits[:,0].cpu().tolist()
                for row,score in zip(group,scores):
                    row["prototype"] = score
                if split == "external":
                    crops, selected = [], []
                    for row,im in zip(group,images):
                        row["main"] = None
                        try:
                            _, crop, _ = analyze_face(im)
                        except ValueError as error:
                            if str(error) != "expected exactly one face in the photo":
                                raise
                            continue
                        crops.append(crop)
                        selected.append(row)
                    if crops:
                        pix=fallback.image_processor(images=crops,return_tensors="pt").pixel_values.to(device)
                        probabilities=incumbent(pixel_values=pix).logits.softmax(dim=1)[:,1].cpu().tolist()
                        for row,p in zip(selected,probabilities):
                            row["main"] = p
        write_csv(OUT/f"{split}-pairs.csv",rows)
        results[split] = summarize(rows)
        groups = {}
        if split == "external":
            for source in ("real","adm","sd21"):
                part=[r for r in rows if r["source"] == source]
                groups[source] = {}
                for key,cutoff in (("prototype",5.499437332153321),("main",0.70)):
                    scored=[r[key] for r in part if r[key] is not None]
                    groups[source][key]=dict(attempts=len(part),scored=len(scored),flagged=sum(s>=cutoff for s in scored))
            results["external_by_source"] = groups
        else:
            results["historical_1000"] = summarize([r for r in rows if r["original_1000"]])
        results["execution"] = dict(device=device,batch=16,threads=4,
            official_main="Archived CPU MTCNN tight-crop probabilities at the pinned incumbent revision; applied 0.70.",
            external_main="Pinned incumbent tight crop with CPU MTCNN, same verified image bytes and model device as prototype.")
        (OUT/"heldout-metrics.json").write_text(json.dumps(results,indent=2)+"\n")
        print(split,len(rows),"paired",flush=True)


if __name__ == "__main__":
    main()
