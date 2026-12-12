"""Original-RGB cheek correspondence diagnostics. No identity, liveness or synthesis decision."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile
from time import perf_counter_ns

import numpy as np
from PIL import Image


GRID = np.linspace(-.12, .12, 9)
U, V = np.meshgrid(GRID, GRID)
LUMA = np.array([.299, .587, .114])
PERMUTATION = np.random.default_rng(2082).permutation(81)
ARMS = ("fixed_rmse", "fixed_zncc", "aligned_rmse", "aligned_zncc",
        "aligned_mean", "aligned_permuted")
ROOT = Path(__file__).resolve().parents[2]


def eye_basis(points):
    """A similarity frame in image coordinates. Perspective changes its interpretation."""
    if points is None:
        return None
    p = np.asarray(points, dtype=float)
    if p.shape != (5, 2) or not np.isfinite(p).all():
        return None
    ex = p[1] - p[0]
    if np.linalg.norm(ex) < 8:
        return None
    ey = np.array([-ex[1], ex[0]])
    return (p[0] + p[1]) / 2, ex, ey


def cheek_patches(rgb, landmarks):
    """Bilinear 9x9 samples in code-value luma, one per image-side cheek; missing is None."""
    basis = eye_basis(landmarks)
    if basis is None or rgb is None:
        return None, None
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("expected original RGB uint8")
    origin, ex, ey = basis
    height, width = image.shape[:2]
    patches = []
    for side in [-.5, .5]:
        xy = origin + (U + side)[..., None] * ex + (V + .55)[..., None] * ey
        xy0 = np.floor(xy).astype(int)
        x, y = xy0[..., 0], xy0[..., 1]
        if x.min() < 0 or y.min() < 0 or x.max() + 1 >= width or y.max() + 1 >= height:
            patches.append(None)
            continue
        dx, dy = (xy - xy0).transpose(2, 0, 1)
        top = (1-dx) * (image[y, x] @ LUMA) + dx * (image[y, x+1] @ LUMA)
        bottom = (1-dx) * (image[y+1, x] @ LUMA) + dx * (image[y+1, x+1] @ LUMA)
        patches.append((1-dy) * top + dy * bottom)
    return tuple(patches)


def patch_metrics(a, b):
    """Larger is closer. RMSE uses RGB luma codes [0,255], correlation is unitless."""
    if a is None or b is None:
        return None, None
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("incompatible patch samples")
    raw = -float(np.sqrt(np.mean((x-y)**2)))
    sx, sy = x.std(), y.std()
    if min(sx, sy) < 2:
        return raw, None
    return raw, float(np.clip(np.mean((x-x.mean()) * (y-y.mean())) / (sx*sy), -1, 1))


def mouth_shape(points):
    """Mouth width and midpoint height relative to the eye axis in inter-eye units."""
    basis = eye_basis(points)
    if basis is None:
        return None
    origin, ex, ey = basis
    corners = np.asarray(points)[3:]
    return np.array([np.linalg.norm(corners[1]-corners[0]) / np.linalg.norm(ex),
                     (corners.mean(axis=0)-origin) @ ey / (ex @ ex)])


@dataclass
class PatchAnchor:
    """One last externally confirmed patch. Missing observations never update appearance."""
    value: np.ndarray | None = None
    missed: int = 0

    def observe(self, patch, visible, threshold=.5):
        if visible is not None and not isinstance(visible, (bool, np.bool_)):
            raise TypeError("visibility must be a boolean or None")
        status = None
        if visible is None:
            status = "unknown_visibility"
        elif not visible:
            status = "hidden"
        elif patch is None:
            status = "missing_measurement"
        else:
            patch = np.asarray(patch, dtype=float)
            if patch.shape != (9, 9) or not np.isfinite(patch).all():
                status = "invalid_measurement"
            elif patch.std() < 2:
                status = "insufficient_texture"
        if status is not None:
            self.missed += 1
            if self.missed > 3:
                self.value = None
            return status, None
        score = patch_metrics(self.value, patch)[1]
        if score is None:
            state = "new_anchor"
        else:
            state = "consistent" if score >= threshold else "discrepant"
        # The input visibility flag comes from external truth in controls; a discrepancy
        # is observed as such and cannot silently replace the region being sought.
        if state == "discrepant":
            self.missed += 1
            if self.missed > 3:
                self.value = None
        else:
            self.value = np.array(patch, copy=True)
            self.missed = 0
        return state, score


def candidate_scores(reference, fixed, aligned):
    scores = {arm: np.full((2, 2), np.nan) for arm in ARMS}
    for i, a in enumerate(reference):
        for j in range(2):
            for group, pair in (("fixed", fixed), ("aligned", aligned)):
                b = pair[j]
                raw, corr = patch_metrics(a, b)
                scores[group + "_rmse"][i, j] = raw
                scores[group + "_zncc"][i, j] = corr
            b = aligned[j]
            if a is not None and b is not None:
                scores["aligned_mean"][i,j] = -abs(a.mean() - b.mean())
                scores["aligned_permuted"][i,j] = patch_metrics(a, b.ravel()[PERMUTATION].reshape(9,9))[1]
    return scores


def retrievals(matrices):
    # Two candidates from the same photograph, matching side vs opposite side.
    values = []
    for name in ARMS:
        xs = matrices[name]
        same, other = np.diag(xs), np.diag(np.fliplr(xs))
        values.append(np.where(np.isfinite(same) & np.isfinite(other),
                               (same > other).astype(float) + .5*(same == other), np.nan))
    return np.stack(values, axis=-1)


def distribution(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return dict(n=len(x), mean=float(x.mean()), p05=float(np.percentile(x,5)),
                median=float(np.median(x)), p95=float(np.percentile(x,95)))


def pilot_summary(rows):
    """Tensor person x lamp x cheek x arm. Resample participant means once across arms."""
    common = np.isfinite(rows).all(axis=-1)
    sums = np.where(common[...,None], rows, 0).sum(axis=(1,2))
    counts = common.sum(axis=(1,2))
    person = sums[counts>0] / counts[counts>0,None]
    if not len(person):
        return {"scheduled_queries": int(common.size), "common_queries": 0}
    draws = np.random.default_rng(2082).integers(len(person),size=(2000,len(person)))
    boot = person[draws].mean(axis=1)
    def ci(v):
        return np.percentile(v,[2.5,97.5]).tolist()
    contrasts = {}
    for i,j in [(2,0),(3,1),(3,2),(3,4),(3,5)]:
        diff = person[:,i]-person[:,j]
        contrasts[ARMS[i]+" minus "+ARMS[j]] = dict(mean=float(diff.mean()),
            ci95=ci(boot[:,i]-boot[:,j]), people_better_equal_worse=[
                int((diff>0).sum()),int((diff==0).sum()),int((diff<0).sum())])
    return dict(scheduled_queries=int(common.size), common_queries=int(common.sum()),
        participants_with_common_queries=len(person), by_arm={
            arm: dict(scorable=int(np.isfinite(rows[...,i]).sum()),
                      common_credit_sum=float(rows[...,i][common].sum()),
                      person_mean=float(person[:,i].mean()), ci95=ci(boot[:,i]),
                      person_distribution=distribution(person[:,i]))
            for i,arm in enumerate(ARMS)}, paired_person_contrasts=contrasts)


def side_audit(templates):
    """Challenge the interpretation with generic-side and local intensity-plane controls."""
    from scipy.stats import t
    # person x lamp x side x y x x, missing localizations remain NaN.
    patches = np.full((len(templates),3,2,9,9),np.nan)
    for person, lamps in enumerate(templates):
        for lamp, pair in enumerate(lamps):
            for side, patch in enumerate(pair):
                if patch is not None:
                    patches[person,lamp,side] = patch
    design = np.column_stack([np.ones(81),U.ravel(),V.ravel()])
    projector = design @ np.linalg.pinv(design)
    output = {}
    for detrend in (False,True):
        flat = patches.reshape(*patches.shape[:3],81)
        if detrend:
            flat = flat-flat@projector
        sd = flat.std(axis=-1,keepdims=True)
        normalized=(flat-flat.mean(axis=-1,keepdims=True))/np.where(sd>=2,sd,np.nan)
        gallery, probe = normalized[:,0], normalized[:,1:]
        same = np.einsum("isf,jlsf->ijls",gallery,probe)/81
        for mirror in (False,True):
            opposite = probe[:,:,::-1,:]
            if mirror:
                opposite = opposite.reshape(*opposite.shape[:3],9,9)[...,::-1].reshape(opposite.shape)
            other = np.einsum("isf,jlsf->ijls",gallery,opposite)/81
            win=np.where(np.isfinite(same)&np.isfinite(other),
                         (same>other).astype(float)+.5*(same==other),np.nan)
            def metrics(people):
                w=win[people][:,people]
                ids=np.arange(len(people))
                own=w[ids,ids].copy()
                w[ids,ids]=np.nan
                # Match cross-person reference controls to available own queries and
                # aggregate lamps/sides within target before equal weighting across people.
                n=np.isfinite(w).sum(axis=0)
                crossed=np.nansum(w,axis=0)/np.where(n>0,n,np.nan)
                common=np.isfinite(own)&np.isfinite(crossed)
                count=common.sum(axis=(1,2))
                paired=[np.where(common,k,0).sum(axis=(1,2))/np.where(count>0,count,np.nan)
                        for k in [own,crossed]]
                return np.array([np.nanmean(k) for k in paired]),int(common.sum())
            ids=np.arange(len(templates))
            estimates,count=metrics(ids)
            diff=float(estimates[0]-estimates[1])
            leave=np.stack([metrics(ids[ids!=i])[0] for i in ids])
            changes=leave[:,0]-leave[:,1]
            se=np.sqrt((len(ids)-1)*np.mean((changes-changes.mean())**2))
            radius=float(t.ppf(.975,len(ids)-1)*se)
            label=("plane_removed" if detrend else "centered")+("_reflected_other" if mirror else "")
            output[label]=dict(paired_queries=count,own_reference=float(estimates[0]),
                other_people_reference=float(estimates[1]),difference=diff,
                approximate_person_jackknife_ci95=[diff-radius,diff+radius])
    return output


def muct(*, audit=False):
    """Read matching development archive members only. Other people are never decoded."""
    from research.perceptual.cohort import partition
    from research.perceptual.review_muct import ARCHIVE, ARCHIVE_SHA
    from research.perceptual.encoder import models
    import torch

    if sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("MUCT archive digest mismatch")
    people = sorted(partition([str(i) for i in range(200,308)])["development"])
    captures = {p:{} for p in people}
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for member in archive:
            match = re.fullmatch(r"jpg/i(\d{3})([tuv])a-[fm][gn]\.jpg", member.name)
            if not match or match[1] not in captures:
                continue
            person, lamp = match.groups()
            if not member.isfile() or lamp in captures[person]:
                raise ValueError("invalid scheduled MUCT member")
            captures[person][lamp] = archive.extractfile(member).read()
    if any(set(captures[p]) != set("tuv") for p in people):
        raise ValueError("incomplete development capture schedule")
    torch.set_num_threads(2)
    detector, _ = models()
    rows, shape, margins, templates = [], [], [], []
    reasons = {lamp: Counter() for lamp in "tuv"}
    local_ms, descriptor_ms, compare_ms = [], [], []
    for person in people:
        by_light = {}
        for lamp in "tuv":
            with Image.open(BytesIO(captures[person].pop(lamp))) as image:
                rgb = np.asarray(image.convert("RGB"))
                start = perf_counter_ns()
                with torch.inference_mode():
                    boxes, probs, points = detector.detect(image, landmarks=True)
                local_ms.append((perf_counter_ns()-start)/1e6)
            good = [] if boxes is None else np.flatnonzero(probs >= .95)
            p = points[good[0]] if len(good)==1 else None
            reason = "ok" if p is not None else ("no_face" if boxes is None else
                     ("multiple_faces" if len(good)>1 else "low_confidence"))
            if p is not None and eye_basis(p) is None:
                p, reason = None, "invalid_landmarks"
            reasons[lamp][reason] += 1
            start = perf_counter_ns()
            by_light[lamp] = (p, cheek_patches(rgb,p), cheek_patches(rgb,by_light["t"][0]) if lamp!="t" else None)
            descriptor_ms.append((perf_counter_ns()-start)/1e6)
        if audit:
            templates.append([by_light[lamp][1] for lamp in "tuv"])
        p0, reference, _ = by_light["t"]
        rr, ss, mm = [], [], []
        for lamp in "uv":
            p1, aligned, fixed = by_light[lamp]
            start = perf_counter_ns()
            matrices = candidate_scores(reference, fixed, aligned)
            rr.append(retrievals(matrices))
            compare_ms.append((perf_counter_ns()-start)/1e6)
            # Keep metric units separate. Margins use the side-specific incorrect region.
            mm.append(np.stack([np.diag(matrices[a])-np.diag(np.fliplr(matrices[a])) for a in ARMS],axis=-1))
            d0, d1 = mouth_shape(p0), mouth_shape(p1)
            ss.append(np.abs(d1-d0) if d0 is not None and d1 is not None else [np.nan,np.nan])
        rows.append(rr)
        shape.append(ss)
        margins.append(mm)
    rows, shape, margins = map(np.asarray,(rows, shape, margins))
    common = np.isfinite(rows).all(axis=-1)
    if audit:
        return side_audit(templates)
    return dict(source="MUCT camera A, original independent lamp exposures", archive_sha256=ARCHIVE_SHA,
        participants=len(people), sittings=len(people), sites=1, scheduled_captures=3*len(people),
        detection_by_lamp=reasons, scheduled_capture_pairs=2*len(people),
        pooled=pilot_summary(rows), lamps={lamp:pilot_summary(rows[:,i:i+1]) for i,lamp in enumerate("uv")},
        same_minus_opposite_margin_common={a:distribution(margins[...,i][common]) for i,a in enumerate(ARMS)},
        absolute_mouth_width_height_change_intereye_units=[distribution(shape[...,i]) for i in range(2)],
        timing_milliseconds={"mtcnn":distribution(local_ms),
        "descriptors_one_grid_first_lamp_two_grids_probe":distribution(descriptor_ms),
        "all_six_rules_two_by_two":distribution(compare_ms)},
        one_patch_bytes=9*9*8, retained_two_patch_payload_bytes=2*9*9*8)


def controls():
    """Distinct fabricated textures and known interventions. Nothing here is a camera capture."""
    points = np.array([[28,24],[60,24],[44,38],[32,49],[56,49]],float)
    shifted = points + [7,4]
    counts, levels = Counter(), {str(t):Counter() for t in [.3,.5,.7]}
    values = {k:[] for k in ("fixed_motion_corr","aligned_motion_corr","exposure_rmse_codes",
        "exposure_corr","shadow_corr","replacement_corr","part_occluder_corr","clip_corr",
        "geometry_similarity_error","geometry_articulation_change")}
    for seed in range(32):
        rng = np.random.default_rng(seed)
        base = rng.integers(24,192,(80,96),dtype=np.uint8)
        image = np.repeat(base[...,None],3,axis=2)
        moved = np.roll(image,(4,7),axis=(0,1))
        a = cheek_patches(image,points)[0]
        fixed = cheek_patches(moved,points)[0]
        aligned = cheek_patches(moved,shifted)[0]
        values["fixed_motion_corr"].append(patch_metrics(a,fixed)[1])
        values["aligned_motion_corr"].append(patch_metrics(a,aligned)[1])
        exposed = cheek_patches((image.astype(float)*.65+28).round().astype(np.uint8),points)[0]
        raw,corr = patch_metrics(a,exposed)
        values["exposure_rmse_codes"].append(-raw)
        values["exposure_corr"].append(corr)
        clipped = cheek_patches(np.minimum(image.astype(float)*2.2,255).astype(np.uint8), points)[0]
        values["clip_corr"].append(patch_metrics(a,clipped)[1])
        # Different latent factors (surface mark versus lamp attenuation) have the same product.
        mask = np.ones(base.shape); mask[:, 27:31] = .35
        pigment = ((base.astype(float)*mask)*1).astype(np.uint8)
        shading = (base.astype(float)*(1*mask)).astype(np.uint8)
        counts["pixel_identical_two_causes"] += int(np.array_equal(pigment,shading))
        shadow = cheek_patches(np.repeat(shading[...,None],3,axis=2),points)[0]
        values["shadow_corr"].append(patch_metrics(a,shadow)[1])
        replacement = cheek_patches(np.roll(image,23,axis=1),points)[0]
        values["replacement_corr"].append(patch_metrics(a,replacement)[1])
        part = a.copy(); part[:, :4] = replacement[:, :4]
        values["part_occluder_corr"].append(patch_metrics(a,part)[1])
        angle=.25
        rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        values["geometry_similarity_error"].append(float(np.linalg.norm(mouth_shape(1.4*points@rot+[4,7])-mouth_shape(points))))
        expressive=points.copy(); expressive[3,0]-=2; expressive[4,0]+=2
        values["geometry_articulation_change"].append(float(mouth_shape(expressive)[0]-mouth_shape(points)[0]))
        for t in [.3,.5,.7]:
            key=str(t)
            track=PatchAnchor()
            track.observe(a, True, t)
            # Positive known mask and unknown geometry block evidence even when
            # the replacement looks identical. Keep expiry and wrong-patch probes separate.
            for visible in [False,False]:
                state,score=track.observe(replacement,visible,t)
                levels[key]["masked_frames_without_score"]+=int(state=="hidden" and score is None)
            levels[key]["recovered_after_two_missing"]+=int(track.observe(aligned,True,t)[0]=="consistent")
            levels[key]["replacement_accepted_if_visibility_incorrect"]+=int(patch_metrics(a,replacement)[1]>=t)
            levels[key]["partial_cover_accepted_if_visibility_incorrect"]+=int(patch_metrics(a,part)[1]>=t)
            levels[key]["identical_cover_accepted_if_visibility_incorrect"]+=int(patch_metrics(a,a)[1]>=t)
            levels[key]["unknown_visibility_abstained"]+=int(track.observe(a,None,t)[1] is None)
            for _ in range(3):
                track.observe(None,False,t)
            levels[key]["fresh_anchor_after_four_missing"]+=int(track.observe(a,True,t)[0]=="new_anchor")
    return dict(fabricated_scenes=32, independent_physical_sources=0, checks=counts,
                measurements={k:distribution(v) for k,v in values.items()}, threshold_sensitivity=levels)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--muct",action="store_true",help="opt into licensed local development inputs")
    parser.add_argument("--audit",action="store_true",help="rerun only the exploratory MUCT side controls")
    args=parser.parse_args()
    report={"fabricated_controls":controls()}
    if args.muct:
        report["physical_muct_development"]=muct()
    if args.audit:
        report["post_result_side_audit"]=muct(audit=True)
    print(json.dumps(report,allow_nan=False,indent=2))


if __name__=="__main__":
    main()
