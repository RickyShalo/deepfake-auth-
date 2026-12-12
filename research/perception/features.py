"""One pass per rendition through frozen models. All individual data stay local."""
from collections import defaultdict
import csv
import hashlib
import io
from pathlib import Path
import resource
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from research.milestone.corruptions import apply
from research.perceptual.encoder import models

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".runtime/phase4/features"
OUTPUT = ROOT / "results/phase4"
CONDITIONS = (("clean", 0), ("jpeg", 3), ("dim_capture", 3), ("message_copy", 3))
CUTOFF = 5.499437332153321


def records(path):
    with (ROOT / path).open(newline="") as f:
        yield from csv.DictReader(f)


def roster():
    panel = {r["source_sha256"]: int(r["label"]) for r in records("results/robustness/paired.csv")
             if r["panel"] == "comparison"}
    fit = {r["sha256"]: int(r["label"]) for r in records("results/sensory/development.csv")
           if r["split"] == "fit"}
    if fit.keys() & panel.keys() or len(fit) != 384 or len(panel) != 128:
        raise ValueError("unexpected source roster")
    groups = set()
    paths = {}
    for r in records("results/development/inventory.csv"):
        digest = r["sha256"]
        if r["role"] not in ("train", "comparison"):
            continue
        pool = fit if r["role"] == "train" else panel
        if digest in pool:
            if digest in paths or r["group"] in groups or pool[digest] != int(r["label"]):
                raise ValueError("duplicate group or incorrect class")
            groups.add(r["group"])
            paths[digest] = r["path"]
    if len(paths) != 512:
        raise ValueError("incomplete inventory")
    order = lambda d: sorted(d, key=lambda key: (d[key], key))
    return [(digest, paths[digest], pool[digest]) for pool in (fit, panel) for digest in order(pool)]


def haar(rgb):
    """Three levels of orthonormal Haar detail, then log(1 + RMS) per direction and channel."""
    array = np.asarray(rgb, dtype=np.float32)
    detail = []
    for _ in range(3):
        a, b = array[::2, ::2], array[::2, 1::2]
        c, d = array[1::2, ::2], array[1::2, 1::2]
        responses = np.stack((a-b+c-d, a+b-c-d, a-b-c+d)) * .5
        detail.append(np.log1p(np.sqrt(np.mean(responses**2, axis=(1, 2)))).ravel())
        array = (a+b+c+d) * .5
    return np.stack(detail)


def pipeline_features(images, processor, model, device):
    """Export summaries for the existing processor and network, without changing inputs."""
    pixels = processor(images=images, return_tensors="pt").pixel_values
    encoded = pixels.to(device)
    output = model(pixel_values=encoded, output_hidden_states=True)
    token = model.vit.layernorm(output.hidden_states[-1][:, 0, :])
    if not torch.allclose(model.classifier(token), output.logits, atol=2e-4):
        raise ValueError("class token does not reconstruct classifier output")
    summaries = {"logit": output.logits.cpu().numpy(), "cls": token.cpu().numpy()}
    for layer in (0, 1, 6, 12):
        patches = output.hidden_states[layer][:, 1:, :]
        summaries[f"block{layer}"] = torch.cat(
            (patches.mean(dim=1), patches.std(dim=1, correction=0)), dim=1).cpu().numpy()
    std = np.asarray(processor.image_std)
    mean = np.asarray(processor.image_mean)
    cropped = (pixels.permute(0, 2, 3, 1).numpy() * std + mean) * 255
    decoded = np.rint(cropped).clip(0, 255).astype(np.uint8)
    for image, recovered in zip(images, decoded):
        resized = image.resize((440, 440), Image.Resampling.BICUBIC)
        if not np.array_equal(np.asarray(resized)[28:412, 28:412], recovered):
            raise ValueError("incorrect processing footprint")
    summaries["normalization_error"] = abs(cropped-decoded).max(axis=(1, 2, 3))
    summaries["input_haar"] = np.array([haar(arr) for arr in decoded])
    return summaries


def localize(image, detector):
    boxes, prob, points = detector.detect(image, landmarks=True)
    if boxes is None or np.sum(prob >= .95) != 1:
        return None, np.full(2, np.nan)
    idx = np.flatnonzero(prob >= .95)[0]
    left, right, nose = points[idx][:3]
    dx, dy = right-left
    spacing = np.hypot(dx, dy)
    if not np.isfinite(spacing) or spacing < 1:
        raise ValueError("invalid landmark geometry")
    return boxes[idx:idx+1], np.array([np.degrees(np.arctan2(dy, dx)),
                                       (nose[0] - (left[0]+right[0])/2) / spacing])


def observe_face(image, clean_box, use_clean, timings):
    detector, identity = models()
    start = perf_counter()
    box, pose = localize(image, detector)
    timings["detect_ms"].append(1000*(perf_counter()-start))
    if use_clean:
        clean_box = box
    vectors = []
    for region in (box, clean_box):
        if region is None:
            vectors.append(np.full(512, np.nan))
        elif region is box and vectors:
            vectors.append(vectors[0])
        else:
            start = perf_counter()
            tensor = detector.extract(image, region, None)
            vectors.append(identity(tensor[None])[0].cpu().numpy())
            timings["crop_encode_ms"].append(1000*(perf_counter()-start))
    return clean_box, np.stack(vectors), pose


@torch.inference_mode()
def main():
    from detector_runtime import community_model
    torch.set_num_threads(3)
    processor, model, device = community_model()
    rows = roster()
    CACHE.mkdir(parents=True, exist_ok=True, mode=0o700)
    clean_boxes = {}
    clocks = defaultdict(list)
    with ZipFile(ROOT / ".runtime/development/official.zip") as archive:
        for family, severity in CONDITIONS:
            data = defaultdict(list)
            first = 384 if family == "message_copy" else 0
            for start in range(first, len(rows), 8):
                images = []
                for digest, path, label in rows[start:start+8]:
                    raw = archive.read(path)
                    if hashlib.sha256(raw).hexdigest() != digest:
                        raise ValueError("source digest mismatch")
                    source = Image.open(io.BytesIO(raw)).convert("RGB")
                    if source.size != (256, 256):
                        raise ValueError("unexpected native dimensions")
                    image = apply(source, digest, family, severity)
                    images.append(image)
                    data["label"].append(label)
                    data["key"].append(digest)
                    t = perf_counter()
                    data["native_haar"].append(haar(image))
                    clocks["native_haar_ms"].append(1000*(perf_counter()-t))
                    if start >= 384:
                        clean_boxes[digest], embeddings, pose = observe_face(
                            image, clean_boxes.get(digest), family == "clean", clocks)
                        data["embedding"].append(embeddings)
                        data["pose"].append(pose)
                        data["pixel_rmse"].append(np.mean(
                            (np.asarray(image, dtype=float)-np.asarray(source))**2)**.5)
                t = perf_counter()
                for key, values in pipeline_features(images, processor, model, device).items():
                    data[key].extend(values)
                clocks["instrumented_batch8_ms"].append(1000*(perf_counter()-t))
            np.savez(CACHE / f"{family}.npz", **data)
            print(family, len(data["label"]), flush=True)
        # Same host, uninstrumented single-image reference. Warm-up beforehand.
        for i in range(35):
            t = perf_counter()
            pixel = processor(images=images[i % 8], return_tensors="pt").pixel_values
            model(pixel_values=pixel.to(device)).logits.item()
            if i >= 3:
                clocks["screen_ms"].append(1000*(perf_counter()-t))
    np.savez(CACHE / "cost.npz", **clocks, device=device, rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    main()
