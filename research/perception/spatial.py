"""Where does a second inspection help? MUCT camera A, old development split only."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import re
import tarfile
from time import perf_counter_ns

from facenet_pytorch import extract_face, fixed_image_standardization
import numpy as np
from PIL import Image, ImageFilter
import torch

from research.perceptual.cohort import partition
from research.perceptual.encoder import models
from research.perceptual.review_muct import ARCHIVE, ARCHIVE_SHA, ROOT
from research.temporal.physical import eye_basis, LUMA

SEED = 4403
REGIONS = ("image_left_eye", "image_right_eye", "nose", "mouth")
CENTERS = np.array([[-.5, 0], [.5, 0], [0, .55], [0, 1.05]])
CONTEXT = ("full", "gray", "feather", "blur")
POLICIES = ("preview", *REGIONS, "learned_fixed", "random", "contrast", "disagreement", "distributed", "dense")


def sample(rgb, points, width, regions):
    """One unit square per region. Do not pad missing samples or interpolate across regions."""
    origin, horizontal, down = eye_basis(points)
    axis = (np.arange(width) + .5) / width - .5
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    xy = origin + (CENTERS[list(regions), None, :] + grid) @ np.stack([horizontal, down])
    inside = ((xy >= 0) & (xy < np.array(rgb.shape[1::-1]) - 1)).all(axis=(1, 2))
    out = np.full(xy.shape[:2], np.nan)
    ij = np.floor(xy[inside]).astype(int)
    x, y = np.moveaxis(ij, -1, 0)
    dx, dy = np.moveaxis(xy[inside] - ij, -1, 0)
    upper = (1 - dx) * (rgb[y, x] @ LUMA) + dx * (rgb[y, x + 1] @ LUMA)
    lower = (1 - dx) * (rgb[y + 1, x] @ LUMA) + dx * (rgb[y + 1, x + 1] @ LUMA)
    out[inside] = (1 - dy) * upper + dy * lower
    return out


def standardized(values):
    centered = values - values.mean(axis=-1, keepdims=True)
    scale = values.std(axis=-1, keepdims=True)
    return centered / np.where(scale >= 2, scale * np.sqrt(values.shape[-1]), np.nan)


def context_crops(crop):
    """Keep exactly the same pixels inside the fixed strip in all four crops."""
    dist = np.maximum(42 - np.arange(160), np.arange(160) - 81)
    strip = torch.from_numpy((dist <= 0).astype(np.float32))[:, None]
    fade = torch.from_numpy(np.clip(1 - dist / 9, 0, 1).astype(np.float32))[:, None]
    blurred = Image.fromarray(crop.byte().permute(1, 2, 0).numpy()).filter(ImageFilter.GaussianBlur(8))
    background = torch.from_numpy(np.array(blurred)).permute(2, 0, 1)
    return torch.stack([crop, strip * crop + (1 - strip) * 128,
                        fade * crop + (1 - fade) * 128, fade * crop + (1 - fade) * background])


def archive_frames():
    if sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("MUCT input archive has changed")
    dev = partition([str(i) for i in range(200, 308)])["development"]
    people = sorted(dev, key=lambda p: sha256(("phase3b-muct:" + p).encode()).digest())
    if len(people) != 54:
        raise ValueError("unexpected MUCT roster")
    seen = set()
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for member in archive:
            match = re.fullmatch(r"jpg/i(\d{3})([tuv])a-[fm][gn]\.jpg", member.name)
            if not match or match[1] not in dev:
                continue
            key = (people.index(match[1]), "tuv".index(match[2]))
            if not member.isfile() or key in seen:
                raise ValueError("invalid scheduled member")
            seen.add(key)
            with Image.open(BytesIO(archive.extractfile(member).read())) as image:
                if image.mode != "RGB" or sorted(image.size) != [480, 640]:
                    raise ValueError("unexpected camera-A format")
                yield *key, image
    if len(seen) != 162:
        raise ValueError("incomplete MUCT schedule")


def timings(values):
    return dict(n=len(values), median_p95_ms=np.percentile(values, [50, 95]).tolist())


@torch.inference_mode()
def extract():
    torch.set_num_threads(2)
    detector, encoder = models()
    patches = {n: np.full((54, 3, 4, n*n), np.nan) for n in (8, 16, 32)}
    embeddings = np.full((54, 3, 4, 512), np.nan, dtype=np.float32)
    stages = {name: [] for name in ("mtcnn", "context_batch_4")}
    counts = {role: Counter() for role in ("fit", "assessment")}
    benchmark = []
    eye_rows = []
    for i, lamp, image in archive_frames():
        stats = counts["fit" if i < 18 else "assessment"]
        start = perf_counter_ns()
        boxes, probs, landmarks = detector.detect(image, landmarks=True)
        stages["mtcnn"].append((perf_counter_ns() - start) / 1e6)
        good = [] if boxes is None else np.flatnonzero(probs >= .95)
        if len(good) != 1:
            reason = "no_face" if boxes is None else ("multiple" if len(good) else "low_confidence")
            stats[reason] += 1
            continue
        k = good[0]
        points = landmarks[k]
        if eye_basis(points) is None:
            stats["invalid_geometry"] += 1
            continue
        stats["ok"] += 1
        rgb = np.asarray(image)
        for n, values in patches.items():
            values[i, lamp] = sample(rgb, points, n, range(4))
        if i >= 18 and lamp:
            benchmark.append((rgb, points))
        if i >= 18:
            # Mirror the vertical limits of extract_face to validate the strip's location.
            dy = detector.margin * (boxes[k, 3] - boxes[k, 1]) / (160 - detector.margin)
            y0 = int(max(boxes[k, 1] - dy / 2, 0))
            y1 = int(min(boxes[k, 3] + dy / 2, image.height))
            eye_rows.extend((points[:2, 1] - y0) * 160 / (y1 - y0))
            start = perf_counter_ns()
            crop = extract_face(image, boxes[k], 160, detector.margin)
            views = context_crops(crop)
            embeddings[i, lamp] = encoder(fixed_image_standardization(views)).numpy()
            stages["context_batch_4"].append((perf_counter_ns() - start) / 1e6)
    eyes = np.asarray(eye_rows)
    observations = dict(localization=counts, detected_eyes=len(eyes),
                        centers_in_strip=int(((eyes >= 42) & (eyes < 82)).sum()),
                        runtime={k: timings(v) for k, v in stages.items()})
    return patches, embeddings[18:], benchmark, observations


def supported_mean(values, axis):
    count = np.isfinite(values).sum(axis=axis)
    return np.nansum(values, axis=axis) / np.where(count, count, np.nan)


def choose(policy, scores, contrast, gallery, fixed, random):
    """Selections use only low-resolution probe data and previously encoded gallery."""
    if policy in REGIONS:
        return REGIONS.index(policy)
    if policy == "learned_fixed":
        return fixed
    if policy == "random":
        return random
    usable = np.isfinite(contrast) & (contrast >= 2)
    if policy == "contrast":
        merit = contrast
    elif policy == "disagreement":
        top = np.argsort(-scores, kind="stable")[:2]
        if not np.isfinite(scores[top]).all():
            return None
        merit = 1 - (gallery[top[0]] * gallery[top[1]]).sum(axis=-1)
        usable &= np.isfinite(merit)
    else:
        raise ValueError("unknown regional policy")
    return int(np.argmax(np.where(usable, merit, -np.inf))) if usable.any() else None


def augment(preview, detail):
    """An unobserved comparison never acts as disagreement or overrides a missing preview."""
    return np.where(np.isfinite(detail), (preview + detail) / 2, preview)


def policy_timings(probes, gallery, fixed):
    """Warm per-probe path, including preview, region selection and only the requested reads."""
    order = np.random.default_rng(SEED)
    times = {key: [] for key in POLICIES}
    for rgb, points in probes:
        for policy in order.permutation(POLICIES):
            start = perf_counter_ns()
            values = sample(rgb, points, 8, range(4))
            correlations = np.einsum("rd,nrd->rn", standardized(values), gallery[8])
            coarse = supported_mean(correlations, 0)
            if policy != "preview":
                if policy in ("distributed", "dense"):
                    regions = range(4)
                else:
                    location = choose(policy, coarse, values.std(-1), gallery[32], fixed,
                                      int(order.integers(4)) if policy == "random" else None)
                    regions = [] if location is None else [location]
                if regions:
                    n = 16 if policy == "distributed" else 32
                    detail = standardized(sample(rgb, points, n, regions))
                    references = gallery[n] if len(regions) == 4 else gallery[n][:, location:location+1]
                    added = supported_mean(np.einsum("rd,nrd->rn", detail, references), 0)
                    augment(coarse, added)
            times[policy].append((perf_counter_ns() - start) / 1e6)
    return {key: timings(values) for key, values in times.items()}


def correlations(patches, indices, withheld=()):
    # Precompute counterfactual reads to score all policies. Selection never sees probe detail.
    gallery, scores = {}, {}
    for n, data in patches.items():
        gallery[n] = standardized(data[indices, 0])
        probes = data[indices, 1:].reshape(-1, 4, n*n).copy()
        probes[:, list(withheld)] = np.nan
        if n == 8:
            contrast = probes.std(-1)
        scores[n] = np.einsum("qrd,nrd->qrn", standardized(probes), gallery[n])
    return gallery, scores, contrast


def strategies(scores, contrast, gallery, fixed, random):
    base = supported_mean(scores[8], 1)
    n = len(base)
    arms = {"preview": base}
    selection = {}
    for policy in (*REGIONS, "learned_fixed", "random", "contrast", "disagreement"):
        detail = np.full_like(base, np.nan)
        choices = Counter()
        for j in range(n):
            if not np.isfinite(base[j]).any():
                continue
            location = choose(policy, base[j], contrast[j], gallery[32], fixed, random[j])
            if location is not None:
                detail[j] = scores[32][j, location]
                choices[REGIONS[location]] += 1
        selection[policy] = dict(requests=choices, usable=int(np.isfinite(detail).any(axis=1).sum()))
        arms[policy] = augment(base, detail)
    for name, scale in (("distributed", 16), ("dense", 32)):
        detail = supported_mean(scores[scale], 1)
        selection[name] = dict(usable=int(np.isfinite(detail).any(axis=1).sum()))
        arms[name] = augment(base, detail)
    for r, name in enumerate(REGIONS):
        arms[name + "_alone"] = scores[32][:, r]
    return arms, selection


def outcome(scores):
    """Rows are probes grouped by owner and lamp. NaNs always retain missing status."""
    owners = np.repeat(np.arange(scores.shape[1]), 2)
    own = scores[np.arange(len(owners)), owners]
    other = np.where(owners[:, None] == np.arange(scores.shape[1]), np.nan, scores)
    closest = np.where(np.isfinite(other), other, -np.inf).max(axis=1)
    scorable = np.isfinite(own) & np.isfinite(closest)
    margin = np.where(scorable, own - closest, np.nan)
    return margin > 0, scorable, margin, own, other


def fit_winner(scores):
    preview = supported_mean(scores[8], 1)
    counts = [int(outcome(augment(preview, scores[32][:, r]))[0].sum()) for r in range(4)]
    return int(np.argmax(counts)), counts


def subset(scores, keep):
    return {n: s[keep.repeat(2)][:, :, keep] for n, s in scores.items()}


def interval(values):
    grouped = values.reshape(-1, 2).mean(axis=1)
    draws = np.random.default_rng(SEED).choice(grouped, (2000, len(grouped)))
    return dict(mean=float(grouped.mean()), ci95=np.percentile(draws.mean(axis=1), [2.5, 97.5]).tolist())


def describe(scores, baseline):
    correct, available, margin, _, _ = outcome(scores)
    previous, old_available, *_ = outcome(baseline)
    return dict(scheduled=len(correct), scorable=int(available.sum()), rank1=int(correct.sum()),
                rank1_by_lamp=correct.reshape(-1, 2).sum(axis=0).tolist(),
                ties=int((margin == 0).sum()), scheduled_success=interval(correct),
                repaired=int((correct & ~previous & old_available).sum()),
                broken=int((~correct & previous & available).sum()),
                mean_margin=float(margin[available].mean()) if available.any() else None)


def paired_contrasts(arms):
    candidate = outcome(arms["disagreement"])[0].astype(float)
    return {name: interval(candidate - outcome(arms[name])[0])
            for name in ("preview", "learned_fixed", "random", "contrast", "distributed")}


def context_analysis(embeddings):
    result = {}
    full = embeddings[:, 1:, 0].reshape(-1, 512) @ embeddings[:, 0, 0].T
    _, _, _, full_own, full_other = outcome(full)
    n = len(embeddings)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), 2000)
    for j, name in enumerate(CONTEXT):
        for k in sorted({0, j}):
            scores = embeddings[:, 1:, j].reshape(-1, 512) @ embeddings[:, 0, k].T
            correct, _, _, own, other = outcome(scores)
            report = describe(scores, full)
            report["rank1_change"] = interval(correct.astype(float) - outcome(full)[0])
            report["genuine_mean"] = float(np.nanmean(own))
            report["other_mean"] = float(np.nanmean(other))
            for group, x, original in (("genuine", own, full_own), ("other", other, full_other)):
                available = np.isfinite(x)
                errors = available & ((x < .6) if group == "genuine" else (x >= .6))
                prior = np.isfinite(original) & ((original < .6) if group == "genuine" else (original >= .6))
                if group == "other":
                    # Same resampling multiplicity in gallery and probe roles, no self-pairs.
                    def frequency(mask):
                        counts = mask.reshape(n, 2, n).sum(axis=1)
                        return ((weights @ counts) * weights).sum(axis=1)
                    rates = frequency(errors) / frequency(available)
                else:
                    rates = weights @ errors.reshape(n, 2).sum(axis=1) / (2*n)
                report[group] = dict(scorable=int(available.sum()), errors=int(errors.sum()),
                    paired_repaired=int((prior & ~errors & available).sum()),
                    paired_broken=int((~prior & errors & np.isfinite(original)).sum()),
                    ci95=np.percentile(rates, [2.5, 97.5]).tolist())
            result[name + "_vs_" + CONTEXT[k]] = report
    return result


def fabricated_controls():
    """Local contrast cannot identify the cause of a textured occluder."""
    rng = np.random.default_rng(SEED)
    values = rng.uniform(64, 192, (32, 4, 64))
    covered = np.arange(len(values)) % 4
    result = {}
    for kind in ("constant", "textured"):
        changed = values.copy()
        changed[np.arange(len(values)), covered] = (128 if kind == "constant"
            else rng.choice([0, 255], (len(values), 64)))
        selected = [choose("contrast", None, row.std(-1), None, None, None) for row in changed]
        available = np.isfinite(standardized(changed)).all(axis=2)
        result[kind] = dict(cases=len(values), inspected_cover=int(np.sum(covered == selected)),
                            cover_passed_contrast=int(available[np.arange(len(values)), covered].sum()))
    return result


def main():
    patches, embeddings, probes, data = extract()
    private = ROOT / ".runtime/phase4/spatial"
    private.mkdir(parents=True, exist_ok=True)
    np.savez(private / "diagnostic.npz", embeddings=embeddings,
             **{str(n): a for n, a in patches.items()})
    _, training, _ = correlations(patches, np.arange(18))
    fixed, counts = fit_winner(training)
    refits = Counter(REGIONS[fit_winner(subset(training, np.arange(18) != i))[0]] for i in range(18))
    gallery, scores, contrast = correlations(patches, np.arange(18, 54))
    random = np.random.default_rng(SEED).integers(4, size=72)
    arms, selection = strategies(scores, contrast, gallery, fixed, random)
    data["reference"] = dict(archive_sha256=ARCHIVE_SHA, fit_people=18, assessment_people=36,
                             fixed=REGIONS[fixed], fixed_counts=counts, leave_one_fit_out=refits)
    data["retrieval"] = {k: describe(v, arms["preview"]) for k, v in arms.items()}
    data["selection"] = selection
    data["disagreement_minus"] = paired_contrasts(arms)
    deleted = []
    for i in range(36):
        keep = np.arange(36) != i
        smaller, _ = strategies(subset(scores, keep), contrast[keep.repeat(2)],
                                {n: g[keep] for n, g in gallery.items()}, fixed, random[keep.repeat(2)])
        deleted.append({k: v["mean"] for k, v in paired_contrasts(smaller).items()})
    data["leave_one_assessment_out"] = {
        k: [min(v[k] for v in deleted), max(v[k] for v in deleted)] for k in deleted[0]}
    data["withheld"] = {}
    for i, name in enumerate((*REGIONS, "all")):
        hidden = (i,) if i < 4 else range(4)
        g, s, quality = correlations(patches, np.arange(18, 54), hidden)
        methods, reads = strategies(s, quality, g, fixed, random)
        data["withheld"][name] = {
            k: dict(correct=int(outcome(methods[k])[0].sum()),
                    scorable=int(outcome(methods[k])[1].sum()), detail_available=reads.get(k, {}).get("usable", 0))
            for k in ("preview", "learned_fixed", "random", "contrast", "disagreement", "distributed")}
    data["context"] = context_analysis(embeddings)
    data["fabricated"] = fabricated_controls()
    data["runtime"]["policy_after_localization"] = policy_timings(probes, gallery, fixed)
    data["numeric_bytes_per_reference"] = {str(n): a[0].nbytes for n, a in gallery.items()}
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
