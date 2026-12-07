"""Check the actual runtime against the archived research preprocessing and locked logits."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import sys
from zipfile import ZipFile
import csv

from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.append(str(ROOT/"research/development"))
from detector_runtime import community_model, screen_image, THRESHOLD
from features import transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results/milestone/integration-parity.json")
    output = parser.parse_args().output
    torch.set_num_threads(4)
    processor,_,device=community_model()
    spec=json.loads((ROOT/".runtime/development/community/preprocessor_config.json").read_text())
    configs=ROOT/"results/development/candidates/community-whole-pretrained.csv"
    with configs.open() as f:
        examples=[r for r in csv.DictReader(f) if r["role"]=="comparison"]
    subset=[r for label in ("0","1") for r in sorted((r for r in examples if r["label"]==label),
               key=lambda r:hashlib.sha256(r["path"].encode()).digest())[:24]]
    deltas=[]; changes=0
    def check_pixels(image):
        ref=transform(image,spec)
        actual=processor(images=image,return_tensors="pt").pixel_values[0]
        return (actual-ref).abs().max().item()
    pixels=[]
    with ZipFile(ROOT/".runtime/development/official.zip") as z:
        for r in subset:
            im=Image.open(io.BytesIO(z.read(r["path"]))).convert("RGB")
            # A deliberately different crop checks the whole-image input contract.
            actual=screen_image(im,Image.new("RGB",(64,64)),"community")
            old=float(r["raw_logit"])
            pixels.append(check_pixels(im))
            deltas.append(abs(actual.score-old))
            changes+=int(actual.rejected!=(old>=THRESHOLD))
    for f in sorted((ROOT/"samples").glob("*.png")):
        pixels.append(check_pixels(Image.open(f).convert("RGB")))
    assert max(pixels)<1e-5 and max(deltas)<.002 and changes==0
    evidence=dict(device=device,locked_score_comparisons=len(deltas),decision_changes=changes,max_raw_logit_difference=max(deltas),
                  processor_cases=len(pixels),max_normalized_pixel_difference=max(pixels))
    output.write_text(json.dumps(evidence,indent=2)+"\n")
    print(evidence)


if __name__=="__main__":main()
