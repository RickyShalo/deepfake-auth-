"""Offline adjudication of measurements from an already reached verifier route."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
from time import perf_counter_ns


ROOT = Path(__file__).resolve().parents[2]
CUTOFF = {"community": 5.499437332153321, "incumbent": .5}
PUBLIC = ROOT / "results/milestone/functional-community.json"


@dataclass
class Replay:
    reason: str
    basis: str
    gates: dict

    @property
    def passed(self):
        return self.reason == "accepted"


def public_records():
    """Login records from the already published fixed digital milestone examples."""
    return [r for r in json.loads(PUBLIC.read_bytes())["records"] if r["route"] in ("photo", "challenge")]


def finite(value):
    return type(value) in (float, int) and isfinite(value)


def replay(row, *, upstream=None, detector_observations=None):
    """Recompute the first terminal gate. The stored verdict and success flag are never consulted.

    Absent scalar measurements may have a per-frame acquisition witness. The caller
    may supply a separately established invalid route or an invalid input witness.
    Numeric challenge replay is conditional on having already reached the live verifier.
    """
    route = row.get("route")
    if route not in ("photo", "challenge"):
        raise ValueError("expected a photo or challenge login")
    live = route == "challenge"
    mode = row.get("challenge_mode", "roll")
    pair = row.get("cross_frame_required", False)
    frames = row.get("frames", [])
    required = 2 if live else 1
    gates = {"context": "not_evaluated" if live else "not_applicable",
             "enrollment": "not_evaluated", "template": "not_evaluated"}
    for index in range(required):
        for item in ("localization", "screen", "identity"):
            gates[f"{item}:{index}"] = "not_evaluated"
    gates["motion"] = "not_evaluated" if live else "not_applicable"
    gates["pair"] = "not_evaluated" if live and pair else "not_applicable"

    def stop(name, status, reason, basis):
        gates[name] = status
        return Replay(reason, basis, gates)

    if upstream is not None:
        if upstream == "invalid_challenge" and live:
            return stop("context", "fail", upstream, "witness")
        if upstream == "invalid_input" and not live:
            return stop("input", "fail", upstream, "witness")
        raise ValueError("incompatible upstream failure")
    if (not isinstance(frames, list) or not frames or len(frames) > required
            or row.get("detector") not in CUTOFF or type(pair) is not bool):
        return Replay("unreconstructible", "incomplete", gates)
    if live:
        if row.get("direction") not in ("left", "right") or mode not in ("roll", "yaw"):
            return stop("context", "missing", "unreconstructible", "incomplete")
        gates["context"] = "reached"

    for index in range(required):
        loc, screen, identity = (f"{k}:{index}" for k in ("localization","screen","identity"))
        if index == len(frames) or not isinstance(frames[index], dict):
            return stop(loc, "missing", "unreconstructible", "incomplete")
        frame = frames[index]
        score = frame.get("score")
        if score is None:
            reason = frame.get("reason")
            if index == 0 and reason == "unknown_enrollment":
                return stop("enrollment", "fail", reason, "witness")
            if reason == "localization":
                gates["enrollment"] = "reached"
                return stop(loc, "unavailable", reason, "witness")
            if reason == "model_unavailable":
                gates["enrollment"] = gates[loc] = "reached"
                return stop(screen, "unavailable", reason, "witness")
            return stop(screen, "missing", "unreconstructible", "incomplete")
        gates["enrollment"] = gates[loc] = "reached"
        # In one shipped regression the injected Screen objects intentionally use
        # different detector families. Use independently instrumented model identities
        # only when supplied; archived records retain their recorded server model.
        detector = row["detector"]
        if detector_observations is not None:
            if index >= len(detector_observations) or detector_observations[index] not in CUTOFF:
                return stop(screen, "missing", "unreconstructible", "incomplete")
            detector = detector_observations[index]
        cutoff = CUTOFF[detector]
        if not finite(score) or frame.get("threshold") != cutoff:
            return stop(screen, "unreliable", "unreconstructible", "incomplete")
        if score >= cutoff:
            return stop(screen, "fail", "synthetic_screen", "numeric")
        gates[screen] = "pass"
        cosine = frame.get("cosine")
        if cosine is None:
            witness = frame.get("reason")
            if witness == "template_unavailable" and index == 0:
                return stop("template", "unavailable", witness, "witness")
            if witness in ("model_unavailable", "identity"):
                gates["template"] = "reached"
                return stop(identity, "unavailable", witness, "witness")
            return stop(identity, "missing", "unreconstructible", "incomplete")
        gates["template"] = "reached"
        if not finite(cosine):
            return stop(identity, "unreliable", "unreconstructible", "incomplete")
        if cosine < .60:
            return stop(identity, "fail", "identity", "numeric")
        gates[identity] = "pass"

    if live:
        key = "tilt_degrees" if mode == "roll" else "yaw"
        first, last = (f.get(key) for f in frames)
        if not (finite(first) and finite(last)):
            return stop("motion", "missing", "unreconstructible", "incomplete")
        left = row["direction"] == "left"
        roll = mode == "roll"
        delta = (last - first) * (-1 if left == roll else 1)
        neutral, minimum = (10., 12.) if roll else (.15, .25)
        if abs(first) > neutral or delta < minimum:
            return stop("motion", "fail", "motion", "numeric")
        gates["motion"] = "pass"
        if pair:
            pair_cosine = row.get("pair_cosine")
            if pair_cosine is None:
                # Explicitly saved null means no finite pair. An absent key gives no evidence.
                if "pair_cosine" in row:
                    return stop("pair", "unavailable", "cross_frame_identity", "witness")
                return stop("pair", "missing", "unreconstructible", "incomplete")
            if not finite(pair_cosine):
                return stop("pair", "unreliable", "unreconstructible", "incomplete")
            if pair_cosine < .50:
                return stop("pair", "fail", "cross_frame_identity", "numeric")
            gates["pair"] = "pass"
    return Replay("accepted", "numeric", gates)


def public_witness(row):
    # These fixture descriptions identify a known engineering intervention.
    if row.get("fixture") in ("changed starting frame", "expired challenge") and not row["frames"]:
        return "invalid_challenge"
    return None


def compare(rows, *, use_public_witness=False, detector_observations=None):
    totals = Counter()
    reasons = Counter()
    work_ns = []
    for i, row in enumerate(rows):
        tick = perf_counter_ns()
        out = replay(row, upstream=public_witness(row) if use_public_witness else None,
                     detector_observations=detector_observations[i] if detector_observations is not None else None)
        work_ns.append(perf_counter_ns() - tick)
        totals[out.basis] += 1
        if out.basis != "incomplete":
            totals["reason_and_accept_flag_match"] += int((out.reason, out.passed) == (row["reason"], row["passed"]))
        reasons[out.reason] += 1
    return dict(records=len(rows), counts=dict(totals), replay_reasons=dict(reasons),
                max_required_frames=max([2 if r["route"] == "challenge" else 1 for r in rows],default=0),
                replay_median_us=sorted(work_ns)[len(work_ns)//2]/1000 if rows else None)
