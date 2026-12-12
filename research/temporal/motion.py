"""Scene-relative image roll on two explicitly assigned supports. Offline research only."""
from collections import Counter
from functools import lru_cache
import json
from time import perf_counter

import numpy as np
from scipy.ndimage import map_coordinates


@lru_cache(maxsize=8)
def ring_coordinates(height, width):
    """Sample five radii per band. Angles increase clockwise on a displayed image."""
    angles = np.radians(np.arange(360))
    fractions = np.array([np.linspace(.41, .47, 5), np.linspace(.29, .35, 5)])
    r = min(height, width) * fractions[..., None]
    return np.array([(height - 1)/2 + r*np.sin(angles), (width - 1)/2 + r*np.cos(angles)])


def signatures(rgb):
    """Single RGB frame -> outer platform and inner panel angular luminance profiles."""
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("expected an RGB frame")
    # Interpolate only the samples needed for the signatures.
    coords = ring_coordinates(*rgb.shape[:2])
    profiles = np.zeros(coords.shape[1:], dtype=float)
    for k, weight in enumerate((.299, .587, .114)):
        profiles += weight * map_coordinates(rgb[..., k], coords, order=1, output=float)
    return profiles.mean(axis=1)


def ring_signatures(rgb):
    return np.asarray([signatures(frame) for frame in rgb])


def register(reference, current):
    """Signed clockwise image roll, or NaN for weak/ambiguous/out-of-range support."""
    a = reference - np.mean(reference)
    b = current - np.mean(current)
    if not np.isfinite([a.std(), b.std()]).all() or min(a.std(), b.std()) < 5:
        return np.nan
    scores = np.fft.irfft(np.conj(np.fft.rfft(a))*np.fft.rfft(b), n=360)
    offsets = np.arange(-36, 37)
    corr = scores[offsets] / (np.linalg.norm(a)*np.linalg.norm(b))
    i = int(np.argmax(corr))
    best = corr[i]
    if i in (0, len(corr)-1) or best < .75 or best-corr[abs(offsets-offsets[i]) > 4].max() < .035:
        return np.nan
    return float(offsets[i])


def eye_roll(points):
    delta = points[:, 1] - points[:, 0]
    result = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
    result[np.linalg.norm(delta, axis=1) < 2] = np.nan
    return result


def measure_clip(rgb, points, *, stationary_reference=False):
    """Report observed projected angles, distinguishing a verified from an assumed reference."""
    if len(rgb) < 2 or np.shape(points) != (len(rgb), 5, 2):
        raise ValueError("need at least two synchronized frames and five 2-D landmarks")
    face = eye_roll(np.asarray(points))
    face -= face[0]
    bands = ring_signatures(rgb)
    platform, panel = np.array([[register(ref, val) for ref, val in zip(bands[0], frame)]
                                for frame in bands]).T
    relative = face-platform
    surround = panel-platform
    outcome = attribute(face, platform, panel, stationary_reference)
    return dict(outcome=outcome, face=face, platform=platform, panel=panel,
                head_relative=relative, panel_relative=surround)


def attribute(face, platform, panel, stationary_reference):
    outcome = "insufficient"
    if stationary_reference and np.isfinite([face, platform, panel]).all():
        head, camera, background = np.max(np.abs([face-platform, platform, panel-platform]), axis=1) >= 12
        if sum(map(int, (head, camera, background))) > 1:
            outcome = "multiple_sources"
        elif head:
            outcome = "head"
        elif camera:
            outcome = "camera"
        elif background:
            outcome = "background"
        else:
            outcome = "still"
    return outcome


CONDITIONS = ("head", "camera", "background", "simultaneous", "still", "insufficient")
PROFILES = ("ramp", "return", "brief")
COLORS = np.array([[245, 15, 15], [15, 245, 15], [15, 15, 245],
                   [245, 15, 245], [15, 245, 245]], dtype=np.uint8)


def read_markers(frame):
    """Five colored point targets are explicit instruments on the synthetic object."""
    points = np.full((5, 2), np.nan)
    for i, color in enumerate(COLORS):
        y, x = np.nonzero(np.all(frame == color, axis=2))
        if len(x):
            points[i] = [x.mean(), y.mean()]
    return points


def control(seed, condition, profile="ramp"):
    """Nine RGB observations, measured fiducials, and the generator's separate world labels."""
    motion = dict(head=(18, 0, 0), camera=(0, -18, 0), background=(0, 0, 18),
                  simultaneous=(34, 16, 0), still=(0, 0, 0), insufficient=(18, 0, 0),
                  twin=(0, -18, -18))
    paths = dict(ramp=np.linspace(0, 1, 9), return_path=[0, .25, .5, .75, 1, .75, .5, .25, 0],
                 brief=[0, .5, 1, .5, 0, 0, 0, 0, 0])
    path = np.asarray(paths["return_path" if profile == "return" else profile])
    signed = path * (-1 if seed % 2 else 1)
    head, camera, background = np.asarray(motion[condition])[:, None] * signed
    size = 112
    center = (size-1)/2
    y, x = np.mgrid[:size, :size] - center
    theta, radius = np.arctan2(y, x), np.hypot(x, y)
    layers = np.where(radius < .25*size, 0, np.where(radius < .39*size, 1, 2))
    phases = np.random.default_rng(seed).uniform(-np.pi, np.pi, (3, 6))
    model = np.array([[-13, -6], [13, -6], [0, 2], [-8, 11], [8, 11]])
    rgb, markers, truth_points = [], [], []
    for angles in zip(head-camera, background-camera, -camera):
        roll = np.radians(angles)
        angle = theta-roll[layers]
        gray = np.full(radius.shape, 128.)
        for j, frequency in enumerate((2, 4, 7, 11, 19, 27)):
            gray += 14*np.sin(frequency*angle + phases[layers, j] + radius*(.02*j))
        if condition in ("insufficient", "twin"):
            gray[layers == 2] = 128
        frame = np.repeat(gray.round().clip(0, 255).astype(np.uint8)[..., None], 3, axis=-1)
        cs, sn = np.cos(roll[0]), np.sin(roll[0])
        projected = model @ np.array([[cs, sn], [-sn, cs]])
        for (xx, yy), color in zip(projected, COLORS):
            frame[np.hypot(x-xx, y-yy) < 1.65] = color
        rgb.append(frame)
        markers.append(read_markers(frame))
        truth_points.append(projected+center)
    return dict(rgb=np.array(rgb), points=np.array(markers), truth_points=np.array(truth_points),
                times=np.arange(9)/12.5, head=head, camera=camera, background=background,
                stationary_reference=condition not in ("insufficient", "twin"))


def distribution(values):
    values = np.asarray(values, dtype=float).ravel()
    valid = values[np.isfinite(values)]
    return dict(scheduled=len(values), measured=len(valid),
                median_p95_max=np.percentile(valid, [50, 95, 100]).tolist() if len(valid) else None)


def confidence_interval(observations, seed=20262):
    """Percentile bootstrap of equal-weight independent seed or person means."""
    means = np.asarray(observations)
    samples = np.random.default_rng(seed).choice(means, (2000, len(means)))
    return np.percentile(samples.mean(axis=1), [2.5, 97.5]).tolist()


def describe_synthetic():
    from verify import tilt_matches
    profiles = {}
    cost = []
    angular_error = {k: [] for k in ("head", "camera", "background")}
    marker_error, order, twins = [], Counter(), 0
    true_direction = []
    for profile in PROFILES:
        conditions = {}
        for condition in CONDITIONS:
            counters = {k: Counter() for k in ("2_frames", "3_frames", "5_frames", "9_frames",
                                                "face_only_history", "moving_panel_as_platform",
                                                "shipped_endpoint", "face_history_gate")}
            for seed in range(12):
                case = control(seed, condition, profile)
                direction = "left" if seed%2 else "right"
                start = perf_counter()
                out = measure_clip(case["rgb"], case["points"], stationary_reference=case["stationary_reference"])
                cost.append(1000*(perf_counter()-start))
                face, platform, panel = (out[k] for k in ("face", "platform", "panel"))
                observed = eye_roll(case["points"])
                # All rotations begin neutral in the generated source.
                counters["shipped_endpoint"][str(bool(tilt_matches(observed[0], observed[-1], direction)))]+=1
                any_cross = any(tilt_matches(observed[0], v, direction) for v in observed[1:])
                counters["face_history_gate"][str(bool(any_cross))]+=1
                naive = "head" if np.max(np.abs(face)) >= 12 else "still"
                counters["face_only_history"][naive]+=1
                counters["moving_panel_as_platform"][attribute(face, panel, panel, True)]+=1
                for n in (2, 3, 5, 9):
                    ix = np.linspace(0, 8, n, dtype=int)
                    counters[f"{n}_frames"][attribute(face[ix], platform[ix], panel[ix],
                                                       case["stationary_reference"])]+=1
                marker_error.extend(np.linalg.norm(case["points"]-case["truth_points"], axis=-1).ravel())
                if case["stationary_reference"]:
                    for key, predicted in (("head", out["head_relative"]), ("camera", -platform),
                                           ("background", out["panel_relative"])):
                        angular_error[key].extend(abs(predicted-case[key]))
                if condition == "insufficient":
                    twin = control(seed, "twin", profile)
                    twins += np.array_equal(twin["rgb"], case["rgb"])
                if condition == "head" and profile == "ramp":
                    # Sampling is ordered. Peak excursion alone is invariant to these permutations.
                    for label, ix in (("ordered", np.arange(9)), ("interior_shuffled", [0,5,1,6,2,7,3,4,8])):
                        path = face[ix]
                        efficiency = abs(path[-1]-path[0])/np.abs(np.diff(path)).sum()
                        order[label+"_monotone_within_1deg"] += bool(np.all(
                            np.diff(path)*(-1 if seed%2 else 1) >= -1))
                        order[label+"_efficiency_above_0.8"] += int(efficiency > .8)
                    true_direction.append(int(np.sign(face[-1])) == (-1 if seed%2 else 1))
            conditions[condition] = counters
        profiles[profile] = conditions
    return dict(seeds=12, synthetic_sequences=12*len(CONDITIONS)*len(PROFILES), frames_per_sequence=9,
                profiles=profiles, identical_rgb_twins=int(twins), twin_comparisons=36,
                measured_fiducial_error_pixels=distribution(marker_error),
                signed_direction_correct=sum(true_direction), temporal_order=order,
                absolute_measurement_error_deg={k:distribution(v) for k,v in angular_error.items()},
                measurement_ms_9_frames=distribution(cost))


def describe_physical():
    from research.temporal.source import clips
    from verify import tilt_matches

    roles = {}
    for role in ("calibration", "assessment"):
        coverage = Counter()
        adjacent = {k: [] for k in ("left_eye", "right_eye", "nose", "left_mouth", "right_mouth")}
        scales, confidence, signed_agreement, displacements, visible_by_person = [], [], [], [], {}
        box_change = []
        pose_motion = {k: [] for k in ("platform", "panel", "head_relative", "panel_relative")}
        for person, _, data in clips(role, fields=("rgb","points","boxes","status","image_valid","confidence","roll")):
            pts = data["points"]
            good = np.isfinite(pts).all(axis=(1,2))
            visible_by_person.setdefault(person, []).extend(good.tolist())
            confidence.extend(data["confidence"])
            boxes = data["boxes"]
            width = boxes[:,2]-boxes[:,0]
            box_change.extend(abs(np.diff(width))/width[:-1])
            inside_box = ((pts >= boxes[:,None,:2]) & (pts <= boxes[:,None,2:])).all(axis=(1,2))
            coverage["localized_with_point_outside_box"] += int((good & ~inside_box).sum())
            psize = np.linalg.norm(pts[:,1]-pts[:,0], axis=1)
            scales.extend(abs(np.diff(psize))/psize[:-1])
            movement = np.linalg.norm(np.diff(pts, axis=0), axis=-1)/psize[:-1,None]
            for i,k in enumerate(adjacent):
                adjacent[k].extend(movement[:,i])
            delta = np.diff(pts[:,:2].mean(axis=1), axis=0)
            displacements.extend(np.linalg.norm(delta, axis=-1))
            # Only compares consistency of two readouts from the same detector.
            signed_agreement.extend(abs(eye_roll(pts)-data["roll"]))
            for k,v in Counter(data["status"]).items():
                coverage["frame_"+str(k)]+=v
            coverage["adjacent_pairs"] += len(pts)-1
            coverage["invalid_then_valid"] += int((~good[:-1] & good[1:]).sum())
            coverage["valid_then_invalid"] += int((good[:-1] & ~good[1:]).sum())
            for j in range(0, len(good)-8, 9):
                span = slice(j,j+9)
                block = measure_clip(data["rgb"][span], pts[span], stationary_reference=False)
                coverage["nine_frame_windows"]+=1
                coverage["source_"+block["outcome"]]+=1
                complete = np.isfinite(block["face"]).all()
                coverage["complete_face"]+=int(complete)
                coverage["complete_two_bands"]+=int(np.isfinite([block["panel"], block["platform"]]).all())
                roll = data["roll"][span]
                for k in pose_motion:
                    vals = block[k]
                    pose_motion[k].append(np.max(abs(vals)) if np.isfinite(vals).all() else np.nan)
                if np.isfinite([roll[0],roll[-1]]).all():
                    coverage["endpoint_available"]+=1
                    if any(tilt_matches(roll[0], roll[-1], d) for d in ("left","right")):
                        coverage["endpoint_crossed_either_direction"]+=1
                if complete:
                    if any(tilt_matches(roll[0], r, d) for r in roll for d in ("left","right")):
                        coverage["sequence_crossed_either_direction"]+=1
        means = [np.mean(v) for v in visible_by_person.values()]
        roles[role]=dict(people=len(means), frames=sum(map(len, visible_by_person.values())),
                         coverage=coverage, mean_person_landmark_coverage=float(np.mean(means)),
                         person_bootstrap95_coverage=confidence_interval(means),
                         adjacent_point_displacement_intereye={k:distribution(v) for k,v in adjacent.items()},
                         adjacent_eye_center_displacement_px=distribution(displacements),
                         adjacent_relative_scale_change=distribution(scales), adjacent_relative_box_width_change=distribution(box_change),
                         detection_confidence=distribution(confidence),
                         eye_angle_agreement_with_cached_same_detector_deg=distribution(signed_agreement),
                         max_abs_change_from_window_start_deg={k:distribution(v) for k,v in pose_motion.items()})
    return roles


def adversarial_checks():
    # One source moves then stops before the other moves. Signed world angles are explicit.
    head = np.array([0.,18,0,0,0])
    camera = np.array([0.,0,0,18,0])
    sequential = attribute(head-camera, -camera, -camera, True)
    # A repeated texture violates the implicit small-displacement prior.
    ref = np.tile(np.random.default_rng(44).normal(100, 25, 90), 4)
    case = control(0, "head")
    case["points"][4, 0] = np.nan
    full = measure_clip(case["rgb"], case["points"], stationary_reference=True)["outcome"]
    ix = [0, -1]
    ends = measure_clip(case["rgb"][ix], case["points"][ix], stationary_reference=True)["outcome"]
    uncovered = control(0, "head")
    hidden = uncovered["rgb"].copy()
    for frame in hidden[3:6]:
        frame[np.all(frame == COLORS[0], axis=-1)] = 128
    recovered = np.asarray([read_markers(frame) for frame in hidden])
    visible = np.isfinite(recovered[:,0]).all(axis=1)
    return dict(hidden_eye_frames=3, measured_eye_presence=visible.tolist(),
                first_reacquired_slot=int(np.flatnonzero(visible & (np.arange(9)>=3))[0]),
                first_reacquired_pixel_error=float(np.linalg.norm(recovered[6,0]-uncovered["truth_points"][6,0])),
                disjoint_world_motion_output=sequential, periodic_texture_shift_deg=95,
                periodic_reported_image_deg=register(ref, np.roll(ref,95)),
                missing_interior_nine_frame_output=full, same_endpoints_only_output=ends)


def main():
    from research.temporal.source import ROOT
    start = perf_counter()
    result = dict(simulated=describe_synthetic(), physical_development=describe_physical(),
                  adversarial_fabricated=adversarial_checks())
    result["array_bytes_for_nine_frames"] = dict(
        input_rgb_112_square=9*112*112*3, input_rgb_vidtimit_256x192=9*192*256*3,
        five_double_xy=9*5*2*8, angular_signatures=9*2*360*8,
        first_frame_signatures_only=2*360*8)
    result["measurement_wall_seconds"] = perf_counter()-start
    (ROOT/"results/phase2/motion.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
