"""Fixed digital interventions on disjoint development sources only."""
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch

from research.milestone.corruptions import SEED, apply, as_rgb
from research.perception.features import ROOT, CUTOFF, records
from research.perception.quality_pixels import select
from research.perception.transfer_pixels import populations
from research.readout.pixels import sources, digest, original_bytes, LOCAL, TOKEN, MIDDLE

CACHE = ROOT / ".runtime/reassessment"
OUT = ROOT / "results/reassessment"
LAYERS = ("block0", "block1", "block6", "block12")
FACTORS = tuple(product((0, 1), repeat=3))
CELLS = ("clean", "noise", "blur", "blur_noise", "gain", "gain_noise", "gain_blur", "dim")
SCHEDULE = CELLS + ("jpeg", "repeat", "pixels")
CAL = ("clean", "jpeg", "dim", "repeat", "pixels")


def roster():
    groups, inventory = sources()
    old, _, _ = select()
    previous, _ = populations()
    external = list(records("results/development/external-inventory.csv"))
    banned = {row["sha256"] for row in records("results/sensory/sources.csv")}
    banned.update(row["sha256"] for row in external)
    earlier = sum(old.values(), []) + previous["transfer"] + groups["assessment"]
    banned.update(earlier)
    codes = [int(row["phash"], 16) for row in external]
    fresh = []
    for label in "01":
        eligible = [h for h, row in inventory.items() if h not in banned
                    and row["role"] == row["split"] == "train" and row["label"] == label]
        eligible.sort(key=lambda h: sha256(("reassessment/factorial/1/"+h).encode()).digest())
        for h in eligible:
            code = int(inventory[h]["phash"], 16)
            if all((code ^ p).bit_count() > 4 for p in codes):
                fresh.append(h)
                if len(fresh) == (int(label)+1)*256:
                    break
        if len(fresh) != (int(label)+1)*256:
            raise ValueError("incomplete fresh panel")
    if len({inventory[h]["group"] for h in earlier+fresh}) != len(earlier)+len(fresh):
        raise ValueError("overlap")
    return dict(calibration=groups["calibration"], fresh=fresh), inventory


def versions(im, h, schedule):
    seed = int.from_bytes(sha256(f"{SEED}/{h}/dim_capture".encode()).digest()[:8], "big")
    noise = np.random.default_rng(seed).normal(0, 12, (256, 256, 3))
    result = {}
    for key, (gain, blur, add) in zip(CELLS, FACTORS, strict=True):
        if key not in schedule:
            continue
        frame = ImageEnhance.Brightness(im).enhance(.60) if gain else im
        if blur:
            frame = frame.filter(ImageFilter.GaussianBlur(1.6))
        result[key] = as_rgb(np.asarray(frame)+noise) if add else frame
    if result["dim"].tobytes() != apply(im, h, "dim_capture", 3).tobytes():
        raise ValueError("compound intervention drift")
    result["jpeg"] = apply(im, h, "jpeg", 3)
    result["repeat"] = apply(im, "repeat/"+h, "dim_capture", 3)
    result["pixels"] = as_rgb(np.mean([np.asarray(result[k]) for k in ("dim", "repeat")], axis=0))
    return [result[k] for k in schedule]


@torch.inference_mode()
def main():
    from detector_runtime import community_model
    torch.set_num_threads(3)
    processor, model, device = community_model()
    if device != "cpu":
        raise ValueError("CPU required")
    groups, inventory = roster()
    CACHE.mkdir(parents=True, exist_ok=True, mode=0o700)
    with ZipFile(ROOT / ".runtime/development/official.zip") as archive:
        for split, names in groups.items():
            schedule = CAL if split == "calibration" else SCHEDULE
            measurements = {k: [] for k in ("scalar", "token", *LAYERS)}
            timings = []
            for start in range(0, len(names), 8):
                images = []
                for h in names[start:start+8]:
                    with Image.open(BytesIO(original_bytes(archive, inventory[h]))) as im:
                        if im.size != (256, 256) or im.mode != "RGB" or im.format != "JPEG":
                            raise ValueError("unexpected input")
                        images.append(versions(im.convert("RGB"), h, schedule))
                for batch in zip(*images, strict=True):
                    t = perf_counter()
                    x = processor(images=list(batch), return_tensors="pt").pixel_values
                    t1 = perf_counter()
                    outputs = model(pixel_values=x, output_hidden_states=True)
                    t2 = perf_counter()
                    token = model.vit.layernorm(outputs.hidden_states[-1][:, 0])
                    torch.testing.assert_close(model.classifier(token), outputs.logits, atol=2e-4, rtol=0)
                    measurements["scalar"].append(outputs.logits.numpy())
                    measurements["token"].append(token.numpy())
                    for k in LAYERS:
                        patches = outputs.hidden_states[int(k[5:])][:, 1:]
                        v = torch.cat((patches.mean(1), patches.std(1, correction=0)), dim=1)
                        measurements[k].append(v.numpy())
                    timings.append([t1-t, t2-t1, perf_counter()-t2])
                    del outputs
                if start % 64 == 0:
                    print(split, start+8, flush=True)
            arrays = {k: np.stack(v).reshape(-1, len(schedule), 8, v[0].shape[-1]).transpose(
                0, 2, 1, 3).reshape(len(names), len(schedule), -1) for k, v in measurements.items()}
            parity = {}
            if split == "calibration":
                with np.load(LOCAL/"calibration.npz") as old:
                    a = old["x"]
                    if digest(names) != str(old["digest"]):
                        raise ValueError("calibration roster")
                    for k, ref in (("scalar", a[..., :1]), ("token", a[..., TOKEN]), ("block6", a[..., MIDDLE])):
                        new = arrays[k][:, :3]
                        parity[k] = float(np.abs(new-ref).max())
                        np.testing.assert_allclose(new, ref, atol=.002, rtol=0)
                        if k == "scalar":
                            np.testing.assert_array_equal(new >= CUTOFF, ref >= CUTOFF)
            y = [int(inventory[h]["label"]) for h in names]
            if not all(np.isfinite(x).all() for x in arrays.values()):
                raise ValueError("missing observation")
            np.savez(CACHE/f"forensic_{split}.npz", **arrays, y=y, digest=digest(names), schedule=schedule,
                     timings=np.array(timings)*1000, parity=json.dumps(parity))
            print(split, digest(names), parity, flush=True)


if __name__ == "__main__":
    main()
