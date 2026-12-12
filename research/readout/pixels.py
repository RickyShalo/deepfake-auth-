"""Extract development-only observations. Keep the measurement cache outside Git."""
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image, JpegImagePlugin
import torch

from research.milestone.corruptions import jpeg
from research.perception.features import CACHE, CUTOFF, ROOT, localize, records
from research.perception.quality_pixels import quality, render, select
from research.perception.transfer_pixels import SCHEDULE, populations
from research.perceptual.encoder import models

LOCAL = ROOT / ".runtime/readout"
OUT = ROOT / "results/readout"
CONDITIONS = SCHEDULE + ("dim2_then_jpeg85",)
TOKEN = slice(8, 392)
MIDDLE = slice(392, 1160)


def digest(names):
    return sha256("".join(names).encode()).hexdigest()


def sources():
    original, inventory = populations()
    previous, _, _ = select()
    external = list(records("results/development/external-inventory.csv"))
    hashes = {r["sha256"] for r in records("results/sensory/sources.csv")}
    hashes.update(r["sha256"] for r in external)
    hashes.update(previous["fresh"] + original["transfer"])
    fingerprints = [int(r["phash"], 16) for r in external]
    new = []
    for label in ("0", "1"):
        candidates = [h for h, r in inventory.items() if h not in hashes and
                      r["role"] == r["split"] == "train" and r["label"] == label]
        keep = []
        for h in sorted(candidates, key=lambda k: sha256(("phase4f/1/"+k).encode()).digest()):
            code = int(inventory[h]["phash"], 16)
            if all((code ^ p).bit_count() > 4 for p in fingerprints):
                keep.append(h)
            if len(keep) == 256:
                break
        if len(keep) != 256:
            raise ValueError("insufficient independent sources")
        new.extend(keep)
    all_names = new + original["transfer"] + sum(previous.values(), [])
    if len(set(inventory[h]["group"] for h in all_names)) != len(all_names):
        raise ValueError("overlapping group")
    return dict(fit=original["fit"], calibration=original["calibration"], assessment=new), inventory


def original_bytes(archive, row):
    if row["role"] != "train" or row["split"] != "train":
        raise ValueError("unauthorized role")
    raw = archive.read(row["path"])
    if sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("source mismatch")
    return raw


def source_checks(raw):
    with Image.open(BytesIO(raw)) as decoded:
        table = sha256(json.dumps(decoded.quantization, sort_keys=True).encode()).hexdigest()
        profile = (decoded.size, decoded.format, decoded.mode, JpegImagePlugin.get_sampling(decoded), table)
        if profile != ((256, 256), "JPEG", "RGB", 2,
                        "c3e17d917125326c43d0721a954c15367c4d46a507a5361604c880f6b265b527"):
            raise ValueError("unexpected development source encoding")
        image = decoded.convert("RGB")
    strips = [(0, 0, 256, 64), (0, 192, 256, 256), (0, 64, 64, 192), (192, 64, 256, 192)]
    outer = np.average([quality(image.crop(box)) for box in strips], axis=0, weights=[2, 2, 1, 1])
    center = quality(image.crop((64, 64, 192, 192)))
    box, pose = localize(image, models()[0])
    alignment = np.full(6, np.nan) if box is None else np.r_[box.ravel()/256, pose]
    return image, np.r_[len(raw), center, outer, alignment].astype(np.float64)


def batch_features(frames, processor, model):
    # No stored attention maps, hooks or modifications to the frozen model.
    pixels = processor(images=frames, return_tensors="pt").pixel_values
    layers = model.vit(pixel_values=pixels, output_hidden_states=True)
    token = layers.last_hidden_state[:, 0]
    patch = layers.hidden_states[6][:, 1:]
    middle = torch.cat((patch.mean(1), patch.std(1, correction=0)), dim=1)
    return np.column_stack((model.classifier(token).numpy(), np.stack([quality(i) for i in frames]),
                            token.numpy(), middle.numpy()))


def fit_features(names, cached):
    block = []
    for i, name in enumerate(("clean", "jpeg", "dim_capture")):
        with np.load(CACHE / f"{name}.npz") as d:
            order = {k: j for j, k in enumerate(d["key"][:384])}
            ix = [order[h] for h in names]
            np.testing.assert_array_equal(d["cls"][ix], cached[:, i, TOKEN])
            block.append(d["block6"][ix])
    return np.concatenate((cached, np.stack(block, axis=1)), axis=-1)


def checked(split, names, labels, cache, schedule, width):
    with np.load(cache) as data:
        x = data["x"]
        if (x.shape != (len(names), len(schedule), width) or not np.isfinite(x).all() or
                str(data["digest"]) != digest(names) or not np.array_equal(data["y"], labels) or
                data["schedule"].tolist() != list(schedule)):
            raise ValueError(f"{split} cache failed roster or completeness checks")
        return x


def load():
    groups, inventory = sources()
    data, profiles, receipts = [], [], {}
    for split, names in groups.items():
        y = np.array([int(inventory[h]["label"]) for h in names])
        schedule = CONDITIONS if split == "assessment" else CONDITIONS[:3]
        cache = LOCAL / f"{split}.npz"
        data.append((checked(split, names, y, cache, schedule, 1160), y))
        with np.load(cache) as saved:
            profiles.append(saved["profile"])
            receipts[split] = dict(n=len(names), digest=digest(names), parity=json.loads(str(saved["checks"])))
    with np.load(LOCAL / "head.npz") as weights:
        head = dict(weights)
    return data, profiles, head, receipts


@torch.inference_mode()
def main():
    from detector_runtime import community_model
    torch.set_num_threads(3)
    processor, model, device = community_model()
    if device != "cpu":
        raise ValueError("use CPU only")
    LOCAL.mkdir(parents=True, exist_ok=True, mode=0o700)
    norm = model.vit.layernorm
    np.savez(LOCAL / "head.npz", w=model.classifier.weight[0].double().numpy(),
             b=model.classifier.bias[0].double().numpy(), gamma=norm.weight.double().numpy(),
             beta=norm.bias.double().numpy())
    groups, inventory = sources()
    with ZipFile(ROOT / ".runtime/development/official.zip") as archive:
        for split, names in groups.items():
            y = [int(inventory[h]["label"]) for h in names]
            frames, profile = zip(*(source_checks(original_bytes(archive, inventory[h])) for h in names))
            schedule = CONDITIONS if split == "assessment" else CONDITIONS[:3]
            checks = {}
            if split != "assessment":
                cached = checked(split, names, y, CACHE/f"readout_{split}.npz", schedule, 392)
            if split == "fit":
                x = fit_features(names, cached)
            else:
                features = []
                for condition in schedule:
                    def transform(im, h):
                        if condition == CONDITIONS[-1]:
                            return jpeg(render(im, h, "dim_capture/2"), 85)
                        return render(im, h, condition)
                    rows = []
                    for i in range(0, len(names), 8):
                        batch = [transform(im, h) for im, h in zip(frames[i:i+8], names[i:i+8])]
                        rows.append(batch_features(batch, processor, model))
                    features.append(np.concatenate(rows))
                    print(split, condition, flush=True)
                x = np.stack(features, axis=1)
                if split == "calibration":
                    checks = dict(logit_max_abs=float(abs(x[..., 0]-cached[..., 0]).max()),
                                  token_max_abs=float(abs(x[..., TOKEN]-cached[..., TOKEN]).max()))
                    np.testing.assert_allclose(x[..., :392], cached, atol=.002, rtol=0)
                    np.testing.assert_array_equal(x[..., 0] >= CUTOFF, cached[..., 0] >= CUTOFF)
                    x[..., :392] = cached
            if not np.isfinite(x).all():
                raise ValueError("missing measurement")
            np.savez(LOCAL / f"{split}.npz", x=x, y=y, profile=profile, digest=digest(names),
                     checks=json.dumps(checks), schedule=schedule)
            print(split, x.shape, flush=True)


if __name__ == "__main__":
    main()
