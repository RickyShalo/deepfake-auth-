"""Offline registered-card controls. No camera, participant or verifier."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

STAGES = ("reference", "spot", "repeat", "lamp", "view")
# A: initial support, B: expected shadow after lamp shift, C: projected nearer
# occluder after view shift and registration to the card. '-' means clear.
EXPECT = {"surface": "AAAA", "shadow": "AABB", "occluder": "AAAC", "transient": "A---"}


def measure(reference, frame):
    """Median code ratios on independently registered patches. No estimated depth."""
    if reference is None or frame is None:
        return "missing"
    if any(x.shape != (64, 96, 3) or x.dtype != np.uint8 for x in (reference, frame)):
        raise ValueError("require registered uint8 RGB cards")
    y, z = (x.mean(axis=2) for x in (reference, frame))
    if min(y.min(), z.min()) < 8 or max(y.max(), z.max()) > 247 or y.std() < 5:
        return "invalid"
    ratio = z / y
    gain = np.median(ratio[4:16, 8:88])
    relative = np.array([np.median(ratio[24:40, x-8:x+8]) for x in (48, 72, 24)]) / gain
    dark = abs(relative - .5) <= .15
    clear = abs(relative - 1) <= .15
    if clear.all():
        return "-"
    if dark.sum() == 1 and (dark | clear).all():
        return "ABC"[dark.argmax()]
    return "invalid"


def interpret(read):
    """Read only the currently scheduled image after recording its predictions."""
    ref = read("reference")
    live = list(EXPECT)
    trace = []
    for i, stage in enumerate(STAGES[1:]):
        expected = {cause: EXPECT[cause][i] for cause in live}
        entry = dict(stage=stage, expected=expected)
        trace.append(entry)
        frame = read(stage)
        observed = measure(ref, frame)
        if observed in ("A", "B", "C", "-"):
            live = [c for c, predicted in expected.items() if predicted == observed]
        entry.update(observed=observed, remaining=live)
    initial = trace[0]["observed"]
    if initial in ("missing", "invalid"):
        outcome = "no_initial_measurement"
    elif not live:
        outcome = "conflict"
    else:
        outcome = live[0] if len(live) == 1 else "unresolved"
    return dict(reference_present=ref is not None, outcome=outcome, trace=trace)


def predict(plan, root):
    """One preassigned row per take, digest-named, registered PNGs or null slots."""
    if plan.get("authorized") is not True or not plan.get("takes"):
        raise ValueError("prior permission and complete plan required")
    results = {}
    for take in plan["takes"]:
        code = take["id"]
        if not re.fullmatch("[A-Za-z0-9_-]{1,32}", code) or code in results:
            raise ValueError("opaque distinct take IDs required")
        if set(take) != {"id", *STAGES}:
            raise ValueError("missing or extra schedule fields")
        seen = set()
        repeated = []

        def read(stage):
            digest = take[stage]
            if digest is None:
                return None
            if not re.fullmatch("[a-f0-9]{64}", digest):
                raise ValueError("invalid digest")
            path = root / digest
            if path.is_symlink() or not path.is_file():
                raise ValueError("declared input absent")
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != digest:
                raise ValueError("altered input")
            if digest in seen:
                repeated.append(stage)
                return None
            seen.add(digest)
            with Image.open(BytesIO(raw)) as im:
                if (im.format, im.mode, im.size) != ("PNG", "RGB", (96, 64)):
                    raise ValueError("use registered 96 x 64 RGB PNG")
                return np.asarray(im)
        results[code] = interpret(read)
        results[code]["repeated_files"] = repeated
    return results


def score(rows, truth):
    if not rows or set(truth) - set(rows):
        raise ValueError("unmatched schedule")
    totals, outcomes, support = Counter(), Counter(), Counter()
    for key, row in rows.items():
        label = truth.get(key, "missing_witness")
        choice = row["outcome"]
        outcomes[choice] += 1
        if not row["reference_present"]:
            support["reference_missing"] += 1
        if row.get("repeated_files"):
            support["file_repeats_withheld"] += len(row["repeated_files"])
        support.update(e["observed"] for e in row["trace"])
        if label in ("unverified", "missing_witness"):
            totals[label] += 1
        elif label not in EXPECT:
            raise ValueError("unknown witness cause")
        elif choice not in EXPECT:
            totals["abstained"] += 1
        else:
            totals["correct" if choice == label else "incorrect"] += 1
    return dict(scheduled=len(rows), outcomes=outcomes, witness_comparison=totals,
                initial_and_followup_measurements=support)


def controls():
    """Counterexamples use the same pixels for distinct causes."""
    base = np.random.default_rng(601).integers(80, 201, (64, 96, 3), dtype=np.uint8)
    samples = {"-": base, "?": None}
    for code, center in zip("ABC", (48, 72, 24)):
        image = base.copy()
        image[24:40, center-8:center+8] //= 2
        samples[code] = image
    # Explicit scripts kept separate from the hypothesis table.
    cases = {"retained": "AAAA", "moved": "AABB", "nearer": "AAAC", "glitch": "A---",
             "no_parallax_measure": "AAA?", "no_initial": "?AAB", "contradiction": "AABC",
             "never_moves": "AAAA"}
    truth = dict(retained="surface", moved="shadow", nearer="occluder", glitch="transient",
                 no_parallax_measure="occluder", no_initial="shadow", contradiction="unverified",
                 never_moves="occluder")
    rows = {}
    for key, script in cases.items():
        frames = dict(zip(STAGES, [samples[k] for k in "-" + script], strict=True))
        rows[key] = interpret(frames.__getitem__)
    return dict(evidence="fabricated only", summary=score(rows, truth), truth=truth, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("controls", "predict", "score"))
    parser.add_argument("--file", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--witness", type=Path)
    args = parser.parse_args()
    if args.mode == "controls":
        result = controls()
    else:
        raw = args.file.read_bytes()
        if sha256(raw).hexdigest() != args.sha256:
            raise ValueError("file differs from lock")
        if args.mode == "predict":
            result = dict(plan=args.sha256, rows=predict(json.loads(raw), args.file.parent))
        else:
            result = score(json.loads(raw)["rows"], json.loads(args.witness.read_bytes()))
    print(json.dumps(result, indent=2))
