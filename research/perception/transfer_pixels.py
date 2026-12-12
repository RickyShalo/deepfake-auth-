"""Measure a second disjoint development sample under the transfer protocol."""
from hashlib import sha256
from io import BytesIO
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from .features import CACHE, ROOT, records
from .quality_pixels import quality, render, select

SCHEDULE = ("clean", "jpeg60", "dim_capture/3", "message_copy/3", "resample/3")


def populations():
    groups, available, _ = select()
    excluded = {r["sha256"] for r in records("results/sensory/sources.csv")}
    excluded.update(groups["fresh"])
    external = list(records("results/development/external-inventory.csv"))
    excluded.update(r["sha256"] for r in external)
    fingerprints = [int(r["phash"], 16) for r in external]
    subjects = []
    for label in ("0", "1"):
        candidates = [k for k, r in available.items() if k not in excluded and
                      r["role"] == "train" and r["label"] == label]
        selected = []
        for name in sorted(candidates, key=lambda k: sha256(("phase4-transfer/1/"+k).encode()).digest()):
            phash = int(available[name]["phash"], 16)
            if min((p ^ phash).bit_count() for p in fingerprints) > 4:
                selected.append(name)
            if len(selected) == 128:
                break
        if len(selected) != 128:
            raise ValueError("insufficient disjoint sources")
        subjects.extend(selected)
    keys = subjects + sum(groups.values(), [])
    if len({available[k]["group"] for k in keys}) != len(keys):
        raise ValueError("source groups cross partitions")
    return dict(fit=groups["fit"], calibration=groups["calibration"], transfer=subjects), available


@torch.inference_mode()
def main():
    from detector_runtime import community_model
    torch.set_num_threads(3)
    processor, model, device = community_model()
    if device != "cpu":
        raise ValueError("expected CPU")
    samples, inventory = populations()
    with ZipFile(ROOT / ".runtime/development/official.zip") as archive:
        for split, keys in samples.items():
            conditions = SCHEDULE if split == "transfer" else SCHEDULE[:3]
            labels = [int(inventory[k]["label"]) for k in keys]
            features = []
            measurements = []
            for condition in conditions:
                saved = {}
                if split == "fit":
                    family = {"jpeg60": "jpeg", "dim_capture/3": "dim_capture"}.get(condition, condition)
                    with np.load(CACHE / f"{family}.npz") as data:
                        saved = dict(zip(data["key"][:384], data["cls"][:384], strict=True))
                    if set(saved) != set(keys):
                        raise ValueError("fit population changed")
                vectors = []
                for start in range(0, len(keys), 8):
                    batch = keys[start:start+8]
                    frames = []
                    for digest in batch:
                        raw = archive.read(inventory[digest]["path"])
                        if sha256(raw).hexdigest() != digest:
                            raise ValueError("invalid original")
                        image = Image.open(BytesIO(raw)).convert("RGB")
                        frames.append(render(image, digest, condition))
                    q = np.stack([quality(frame) for frame in frames])
                    if saved:
                        tokens = torch.tensor(np.stack([saved[k] for k in batch]))
                    else:
                        t = perf_counter()
                        inputs = processor(images=frames, return_tensors="pt").pixel_values
                        tokens = model.vit(pixel_values=inputs).last_hidden_state[:, 0]
                        measurements.append(1000*(perf_counter()-t))
                    logits = model.classifier(tokens)
                    vectors.append(np.column_stack([logits.numpy(), q, tokens.numpy()]))
                features.append(np.concatenate(vectors))
                print(split, condition, flush=True)
            np.savez(CACHE / f"readout_{split}.npz", x=np.stack(features, axis=1), y=labels,
                     digest=sha256("".join(keys).encode()).hexdigest(), ms=measurements, schedule=conditions)


if __name__ == "__main__":
    main()
