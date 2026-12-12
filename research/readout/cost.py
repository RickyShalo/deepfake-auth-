"""Warm single-image paired profiling from image bytes to the two decisions."""
from io import BytesIO
from itertools import permutations
import json
import resource
import sys
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

from detector_runtime import community_model, screen_image, THRESHOLD
from research.perception.representations import fit
from .pixels import MIDDLE, OUT, ROOT, TOKEN, load, original_bytes, sources
from .study import calibrate, linear


def parameters(train, calibration):
    x, y = train
    cal, labels = calibration
    y = np.repeat(y, x.shape[1])
    x = x.reshape(len(y), -1)
    t = perf_counter_ns()
    w, b = fit(x[:, TOKEN], y)
    t1 = perf_counter_ns()
    fit_ms = (t1-t)*1e-6
    token = linear(cal[..., TOKEN], w, b)
    token_params = calibrate("token", token, labels)
    t2 = perf_counter_ns()
    cal_ms = (t2-t1)*1e-6
    v, d = fit(x[:, MIDDLE], y)
    t3 = perf_counter_ns()
    combined = .5*(linear(cal[..., MIDDLE], v, d)+token)
    combined_params = calibrate("combined", combined, labels)
    times = dict(token_fit_ms=fit_ms, token_calibrate_ms=cal_ms, middle_fit_ms=(t3-t2)*1e-6,
                 combined_calibrate_ms=(perf_counter_ns()-t3)*1e-6)
    return ((w, b), (v, d), token_params, combined_params), times


@torch.inference_mode()
def screen(mode, raw, settings):
    (w, b), (v, d), *params = settings
    start = perf_counter_ns()
    with Image.open(BytesIO(raw)) as image:
        frame = image.convert("RGB")
    t1 = perf_counter_ns()
    if mode == "shipped":
        result = screen_image(frame, None, detector="community")
        raw_logit, rejected = result.score, result.rejected
        t2 = perf_counter_ns()
        extra = dict(screen=(t2-t1))
        answer = None
    else:
        processor, model, device = community_model()
        inputs = processor(images=frame.convert("RGB"), return_tensors="pt").pixel_values.to(device)
        t2 = perf_counter_ns()
        middle = mode == "combined"
        state = model.vit(pixel_values=inputs, output_hidden_states=middle)
        token = state.last_hidden_state[:, 0]
        raw_logit = model.classifier(token).item()
        rejected = raw_logit >= THRESHOLD
        if not np.isfinite(raw_logit):
            raise ValueError("nonfinite logit")
        t3 = perf_counter_ns()
        if middle:
            patches = state.hidden_states[6][0, 1:]
            pooled = torch.cat((patches.mean(0), patches.std(0, correction=0)))
        t4 = perf_counter_ns()
        vector = token[0].cpu().numpy().astype(float)
        if middle:
            features = pooled.cpu().numpy().astype(float)
        t5 = perf_counter_ns()
        value = linear(vector, w, b)
        if middle:
            value = .5*(value+linear(features, v, d))
        t6 = perf_counter_ns()
        cut, a, bias = params[int(middle)]
        answer = (value, value >= cut, expit(a*value+bias))
        t7 = perf_counter_ns()
        extra = dict(process=t2-t1, encoder_and_head=t3-t2, summarize=t4-t3, movement=t5-t4,
                     arithmetic=t6-t5, probability_and_decision=t7-t6)
    return raw_logit, rejected, answer, dict(decode=t1-start, **extra)


def stats(values):
    return dict(p50_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)))


def main():
    torch.set_num_threads(3)
    groups, _, _, _ = load()
    settings, times = parameters(*groups[:2])
    del groups
    samples, inventory = sources()
    _, _, device = community_model()
    if device != "cpu":
        raise ValueError("expected CPU")
    names = samples["assessment"]
    schedule = sum(([names[i], names[i+256]] for i in range(27)), [])
    modes = ("shipped", "token", "combined")
    orders = list(permutations(modes))
    measurements = {key: [] for key in modes}
    parity = 0.
    with ZipFile(ROOT / ".runtime/development/official.zip") as archive:
        for i, h in enumerate(schedule):
            raw = original_bytes(archive, inventory[h])
            reference = {}
            for mode in orders[i % len(orders)]:
                start = perf_counter_ns()
                logit, rejected, answer, elapsed = screen(mode, raw, settings)
                elapsed["total"] = perf_counter_ns()-start
                reference[mode] = (logit, rejected)
                if i >= 6:
                    measurements[mode].append(elapsed)
                if answer is not None and not np.isfinite(answer).all():
                    raise ValueError("invalid readout")
            for mode in modes[1:]:
                parity = max(parity, abs(reference["shipped"][0]-reference[mode][0]))
                if reference["shipped"][1] != reference[mode][1] or parity > .002:
                    raise ValueError("head parity failed")
    def series(mode, field):
        return np.array([r[field] for r in measurements[mode]])*1e-6

    details = {mode: {field: stats(series(mode, field)) for field in rows[0]}
               for mode, rows in measurements.items()}
    boot = np.random.default_rng(456).integers(0, 48, (2000, 48))
    for mode in modes[1:]:
        delta = series(mode, "total") - series("shipped", "total")
        details[mode]["paired_delta"] = dict(**stats(delta), faster=int((delta < 0).sum()),
            median_ci95=np.percentile(np.median(delta[boot], axis=1), [2.5, 97.5]).tolist())
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    report = dict(cpu_threads=3, warmup=6, pairs=48, max_logit_error=parity, times=details,
                  process_peak_bytes=rss, one_time=times, token_state_bytes=8*(384+1+3),
                  combined_state_bytes=8*(384+768+2+3), token_copy_bytes=384*8,
                  pooled_copy_bytes=768*8, combined_hidden_payload_bytes=13*577*384*4)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cost.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
