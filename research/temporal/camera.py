"""Independent optical-axis motion diagnostic on the original TUM Freiburg 1 RPY recording."""
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
import tarfile
from time import perf_counter

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / ".runtime/phase2/freiburg1_rpy.tgz"
SHA = "78103722a25873dbbb4de027eaa8c810a6382100691f02b6cf95c3adc91c4ac1"


def read_source():
    with ARCHIVE.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("unexpected TUM archive")
    images = {}
    trajectory = None
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            path = Path(member.name)
            if path.name == "groundtruth.txt":
                trajectory = np.loadtxt(BytesIO(archive.extractfile(member).read()))
            if path.parent.name == "rgb" and path.suffix == ".png":
                with Image.open(BytesIO(archive.extractfile(member).read())) as im:
                    images[float(path.stem)] = np.asarray(im.convert("RGB").resize((192,144), Image.Resampling.BOX))
    if trajectory is None or not images or not np.all(np.diff(trajectory[:, 0]) > 0):
        raise ValueError("incomplete camera record")
    return images, trajectory


def displacement(a, b, x, y):
    patch = a[y-5:y+6, x-5:x+6]
    if patch.std() < 5:
        return None
    query = patch - patch.mean()
    windows = sliding_window_view(b[y-17:y+18, x-17:x+18], (11,11))
    w = windows - windows.mean(axis=(-1,-2), keepdims=True)
    denom = np.sqrt((w*w).sum(axis=(-1,-2)) * (query*query).sum())
    ncc = np.divide((w*query).sum(axis=(-1,-2)), denom,
                    out=np.full_like(denom, -1), where=denom > 0)
    dy, dx = np.unravel_index(ncc.argmax(), ncc.shape)
    if ncc[dy, dx] < .55:
        return None
    return dx-12, dy-12


def sparse_roll(first, last):
    """Small image rotation plus 2-D translation fitted to patch displacements."""
    a, b = [np.asarray(Image.fromarray(frame).convert("L"), dtype=float) for frame in (first,last)]
    h, w = a.shape
    positions, shifts = [], []
    for y in np.linspace(18, h-19, 4).astype(int):
        for x in np.linspace(18, w-19, 6).astype(int):
            shift = displacement(a, b, x, y)
            if shift is not None:
                positions.append([x-(w-1)/2, y-(h-1)/2])
                shifts.append(shift)
    if len(shifts) < 6:
        return np.nan
    x, y = np.asarray(positions).T
    ones, zeros = np.ones(len(x)), np.zeros(len(x))
    design = np.stack((np.column_stack((ones,zeros,-y)), np.column_stack((zeros,ones,x))),axis=1)
    shifts = np.asarray(shifts)
    def fit(mask):
        return np.linalg.lstsq(design[mask].reshape(-1,3), shifts[mask].ravel(), rcond=None)[0]
    first_fit = fit(np.ones(len(x), bool))
    inliers = np.linalg.norm(design @ first_fit - shifts, axis=1) <= 2.5
    return np.degrees(fit(inliers)[2]) if inliers.sum() >= 6 else np.nan


def matched_truth(times, trajectory):
    ix = np.array([np.argmin(abs(trajectory[:,0] - t)) for t in times])
    if np.max(abs(trajectory[ix,0] - times)) > .020:
        return None
    r0, r1 = Rotation.from_quat(trajectory[ix,4:8])
    return np.degrees((r0.inv()*r1).as_rotvec())


def errors(estimate, truth, use):
    err = (estimate - truth)[use & np.isfinite(estimate)]
    return dict(scheduled=int(use.sum()), scored=len(err),
                bias=float(err.mean()) if len(err) else None,
                mean_abs=float(abs(err).mean()) if len(err) else None,
                median_p95_max_abs=np.percentile(abs(err),[50,95,100]).tolist() if len(err) else None)


def integrated_camera_roll(profiles):
    """Accumulate signed image increments and invert once for a stationary scene.

    Profiles must be in chronological order. An unsupported intermediate segment
    makes the entire path unmeasured. This additive model assumes in-plane roll.
    """
    from research.temporal.motion import register
    if len(profiles) < 2:
        raise ValueError("need at least two sampled profiles")
    return -sum(register(a, b) for a, b in zip(profiles, profiles[1:]))


def temporal_review(images, times, truth, direct, dominant):
    """Post-primary comparison at exactly the original mocap endpoints."""
    from research.temporal.motion import signatures
    steps = {"two_frames": 6, "three_frames": 3, "seven_frames": 1}
    estimates = {key:np.full(len(truth), np.nan) for key in steps}
    costs = {key:[] for key in steps}
    for index, start in enumerate(range(0, len(times)-6, 7)):
        if not np.isfinite(truth[index]):
            continue
        for name, step in steps.items():
            begin = perf_counter()
            profiles = [signatures(images[times[start + offset]])[0]
                        for offset in range(0, 7, step)]
            estimates[name][index] = integrated_camera_roll(profiles)
            costs[name].append(1000*(perf_counter()-begin))
    np.testing.assert_allclose(estimates["two_frames"], direct, equal_nan=True)
    output = {"ms_per_pair_median_p95":{k:np.percentile(v,[50,95]).tolist() for k,v in costs.items()}}
    valid = np.isfinite(truth)
    finite_direct = np.isfinite(direct)
    zero = np.zeros(len(truth))
    for label, eligible in (("all",valid), ("roll_dominant",dominant),
                            ("other_axes_or_small_roll",valid & ~dominant)):
        common = eligible & np.logical_and.reduce([np.isfinite(v) for v in estimates.values()])
        out = dict(eligible=int(eligible.sum()), common=int(common.sum()),
                   common_zero=errors(zero, truth, common), methods={})
        for name, estimate in estimates.items():
            measured = eligible & np.isfinite(estimate)
            shared = measured & finite_direct
            gained = measured & ~finite_direct
            out["methods"][name] = dict(native=errors(estimate,truth,eligible),
                zero_on_native=errors(zero,truth,measured), on_common=errors(estimate,truth,common),
                all_pairs_zero_imputed=errors(np.where(np.isfinite(estimate),estimate,0),truth,eligible),
                gained_over_endpoints=int(gained.sum()),
                lost_from_endpoints=int((eligible & finite_direct & ~measured).sum()),
                error_on_newly_measured=errors(estimate,truth,gained), zero_on_newly_measured=errors(zero,truth,gained),
                mean_abs_error_minus_endpoint_on_shared=float(
                    np.mean(abs(estimate[shared]-truth[shared])-abs(direct[shared]-truth[shared])))
                    if shared.any() else None)
        output[label] = out
    return output


def main():
    from research.temporal.motion import ring_signatures, register
    images, trajectory = read_source()
    times = sorted(images)
    rows = []
    costs = []
    for i in range(0,len(times)-6,7):
        t0, t1 = times[i],times[i+6]
        truth = matched_truth([t0,t1],trajectory)
        if truth is None:
            rows.append([np.nan]*5)
            continue
        a,b = images[t0],images[t1]
        start = perf_counter()
        s = -sparse_roll(a,b)
        mid = perf_counter()
        # Stationary peripheral band, same estimator as the multi-layer controls.
        aa, bb = ring_signatures(np.stack([a,b]))
        image_angle = register(aa[0],bb[0])
        ring = -image_angle if image_angle is not None else np.nan
        costs.append([1000*(mid-start),1000*(perf_counter()-mid)])
        rows.append([*truth,s,ring])
    x,y,z,s,r = np.asarray(rows).T
    valid = np.isfinite(z)
    output = dict(source="TUM RGB-D fr1/rpy, independent optical mocap", sha256=SHA,
                  sources=1, recordings=1, rgb_frames=len(images), scheduled_pairs=len(rows),
                  paired_with_mocap=int(valid.sum()), pair_ms_median=float(1000*np.median(
                      [times[i+6]-times[i] for i in range(0,len(times)-6,7)])),
                  ms_median_p95_sparse_ring=np.percentile(costs,[50,95],axis=0).tolist(), strata={})
    for key, mask in (("all",valid),("roll_dominant",valid & (abs(z)>=2) & (np.hypot(x,y)<=.5*abs(z)))):
        output["strata"][key] = {}
        for support, selection in (("native",mask),("sparse_support",mask & np.isfinite(s)),
                                   ("ring_support",mask & np.isfinite(r)),
                                   ("common",mask & np.isfinite(s) & np.isfinite(r))):
            output["strata"][key][support] = {name:errors(val,z,selection) for name,val in
                (("zero",np.zeros(len(z))),("sparse",s),("ring",r))}
    # Independent post-result review: complementary fits may increase measurable coverage.
    output["exploratory_fallback"] = {}
    for key, mask in (("all",valid),("roll_dominant",valid & (abs(z)>=2) & (np.hypot(x,y)<=.5*abs(z)))):
        ring_first=np.where(np.isfinite(r),r,s)
        sparse_first=np.where(np.isfinite(s),s,r)
        union=mask & np.isfinite(ring_first)
        output["exploratory_fallback"][key] = dict(
            eligible=int(mask.sum()), union=int(union.sum()),
            missing=int((mask & ~union).sum()),
            zero_on_union=errors(np.zeros(len(z)),z,union),
            ring_first=errors(ring_first,z,mask), sparse_first=errors(sparse_first,z,mask),
            all_pairs_zero_imputed_ring_first=errors(np.nan_to_num(ring_first),z,mask),
            all_pairs_zero_imputed_sparse_first=errors(np.nan_to_num(sparse_first),z,mask))
    dominant=valid & (abs(z)>=2) & (np.hypot(x,y)<=.5*abs(z))
    output["exploratory_temporal_integration"] = temporal_review(images,times,z,r,dominant)
    destination = ROOT / "results/phase2/camera.json"
    destination.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
