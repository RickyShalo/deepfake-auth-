"""One offline measurement per scheduled image. Keep every intermediate private."""
from hashlib import sha256
from io import BytesIO
from runpy import run_path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from research.milestone.corruptions import apply, as_rgb, resample
from research.perception.features import ROOT, records
from research.perception.quality_pixels import select
from research.perception.transfer_pixels import populations
from research.readout.pixels import sources, digest, original_bytes, batch_features, CONDITIONS
from research.reassessment.forensic_pixels import roster

CACHE = ROOT / ".runtime/phase6_origin"
BRANCHES = ("original", "bicubic", "taesd", "taef1", "stylegan")
CHAINS = CONDITIONS[:3]
N = 96
PINS = {
    "taef1_decoder.pth": "beae86f2eeaf0cea884dc8ffe639fb297dac8c984441bb53420f07d767785104",
    "taef1_encoder.pth": "1d1ad34546aea0edd99dc2db9411d870319f428ced5065c6464582c17c070536",
    "taesd.py": "5943493eb291f768e0a87dd9b54c60461d3be0a9141003db7f62bd6b8e9efa6f",
    "taesd_decoder.pth": "02873377c3f4659cd9f9adb2f718dcb434ba4c7bba3af3ee7bb95cbdabe2d3cf",
    "taesd_encoder.pth": "15bc6128f0ac51c673d3427216082ebfa62402ffc89763af74edfe259b32d49d",
}


def select_sources():
    previous, inventory = roster()
    groups, _ = sources()
    old, _, _ = select()
    earlier, _ = populations()
    external = list(records("results/development/external-inventory.csv"))
    banned = {r["sha256"] for r in records("results/sensory/sources.csv")}
    banned.update(row["sha256"] for row in external)
    banned.update(sum(old.values(), []) + earlier["transfer"] + sum(groups.values(), []) + previous["fresh"])
    codes = [int(row["phash"], 16) for row in external]
    used = {inventory[h]["group"] for h in banned if h in inventory}
    schedule = []
    for label in "01":
        eligible = [h for h, row in inventory.items() if h not in banned
                    and row["role"] == row["split"] == "train" and row["label"] == label]
        eligible.sort(key=lambda h: sha256(("phase6/origin/1/"+h).encode()).digest())
        keep = []
        for h in eligible:
            row = inventory[h]
            if row["group"] not in used and all((int(row["phash"], 16)^p).bit_count() > 4 for p in codes):
                keep.append(h)
                used.add(row["group"])
                if len(keep) == N:
                    break
        if len(keep) != N:
            raise ValueError("insufficient independent groups")
        schedule.extend(keep)
    return schedule, inventory


def encoders():
    for name, pin in PINS.items():
        if sha256((CACHE/name).read_bytes()).hexdigest() != pin:
            raise ValueError("wrong version of tiny autoencoder")
    cls = run_path(str(CACHE/"taesd.py"))["TAESD"]
    return [cls(CACHE/f"{k}_encoder.pth", CACHE/f"{k}_decoder.pth").eval() for k in BRANCHES[2:4]]


def render(im, h):
    return [im, apply(im, h, "jpeg", 3), apply(im, h, "dim_capture", 3)]


@torch.inference_mode()
def main():
    from detector_runtime import community_model
    torch.set_num_threads(3)
    names, inventory = select_sources()
    print("Scheduled", len(names), digest(names), flush=True)
    codecs = encoders()
    processor, model, device = community_model()
    if device != "cpu":
        raise ValueError("use CPU for detector parity")
    rows, times, errors = [], [], []
    with ZipFile(ROOT / ".runtime/development/official.zip") as archive:
        def decode(h):
            with Image.open(BytesIO(original_bytes(archive, inventory[h]))) as im:
                if im.size != (256, 256) or im.mode != "RGB" or im.format != "JPEG":
                    raise ValueError("source encoding")
                return im.convert("RGB")
        for i, h in enumerate(names[:N]):
            start = perf_counter()
            src = decode(h)
            matched = [src, resample(src, .5)]
            tensor = torch.from_numpy(np.array(src)).permute(2, 0, 1)[None].float()/255
            for codec in codecs:
                out = codec.decoder(codec.encoder(tensor)).clamp(0, 1)
                matched.append(as_rgb(out[0].permute(1, 2, 0).numpy()*255))
            errors.append([np.square(np.asarray(a, float)-src).mean() for a in matched[1:]])
            views = [v for im in matched for v in render(im, h)]
            views.extend(render(decode(names[i+N]), names[i+N]))
            ready = perf_counter()
            x = np.vstack([batch_features(chunk, processor, model) for chunk in (views[:8], views[8:])])
            if x.shape != (15, 1160) or not np.isfinite(x).all():
                raise ValueError("measurement failed")
            rows.append(x.reshape(5, 3, -1))
            times.append([ready-start, perf_counter()-ready])
            if i % 8 == 0:
                print(i+1, times[-1], flush=True)
    np.savez(CACHE/"measurements.npz", x=rows, times=times, mse=errors, digest=digest(names),
             branches=BRANCHES, chains=CHAINS)
    print("All completed", np.sum(times, axis=0))


if __name__ == "__main__":
    main()
