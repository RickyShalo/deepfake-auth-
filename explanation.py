"""Transient, display-only projection of an actual Outcome. No scoring or inference."""
from dataclasses import dataclass
from math import isfinite

from detector_runtime import THRESHOLD
from enroll import MIN_PHOTOS
from face_utils import FACE_CONFIDENCE, MATCH_THRESHOLD
from outcome import score_text
from verify import PAIR_THRESHOLD, ROLL_CHANGE, ROLL_NEUTRAL, YAW_CHANGE, YAW_NEUTRAL, directed_change


@dataclass(frozen=True)
class Check:
    group: str
    state: str
    value: str = ""
    requirement: str = ""
    detail: str = ""
    slot: str = ""

    @property
    def label(self):
        return f"{self.group} · {self.slot}" if self.slot else self.group

    @property
    def status(self):
        if self.state == "passed" and self.group == "Synthetic screening":
            return "Cleared"
        return self.state.replace("_", " ").capitalize()


@dataclass(frozen=True)
class Explanation:
    reason: str
    passed: bool
    summary: str
    checks: tuple[Check, ...]


def measured(value):
    return value is not None and isfinite(value)


def frame_checks(row, slot, enrolling):
    reason = row.get("reason")
    location = "not_evaluated"
    if reason == "localization":
        location = "insufficient"
    elif reason == "localization_unavailable":
        location = "unavailable"
    elif reason == "template_unavailable" and "score" not in row:
        location = "not_evaluated"
    elif reason in {"accepted", "identity", "synthetic_screen", "template_unavailable",
                    "model_unavailable", "invalid_embedding"}:
        location = "passed"
    yield Check("Face localization", location, requirement=f"One face at confidence ≥ {FACE_CONFIDENCE}", slot=slot)

    score, bound = row.get("score"), row.get("threshold")
    if measured(score) and measured(bound):
        unit = "raw logit" if bound == THRESHOLD else "fallback score"
        yield Check("Synthetic screening", "failed" if reason == "synthetic_screen" else "passed",
                    f"{score_text(score, bound)} {unit}", f"Must be below {bound}", slot=slot)
    else:
        state = "unavailable" if reason == "model_unavailable" else "not_evaluated"
        yield Check("Synthetic screening", state, slot=slot)

    if enrolling:
        if reason in {"invalid_embedding", "model_unavailable"} and measured(score):
            yield Check("Enrollment", "insufficient" if reason == "invalid_embedding" else "unavailable",
                        detail="No usable face embedding.", slot=slot)
        return

    cosine = row.get("cosine")
    state = "not_evaluated"
    if reason == "identity":
        state = "failed" if measured(cosine) else "insufficient"
    elif reason == "accepted":
        state = "passed" if measured(cosine) else "insufficient"
    elif reason == "model_unavailable" and measured(score):
        state = "unavailable"
    yield Check("Identity", state, f"{score_text(cosine, MATCH_THRESHOLD)} cosine" if measured(cosine) else "",
                f"At least {MATCH_THRESHOLD:.2f}", slot=slot)


def response_checks(outcome, gesture, direction, pair_check):
    roll = gesture == "roll"
    key, unit = ("tilt_degrees", "°") if roll else ("yaw", " eye spacings")
    neutral, minimum = (ROLL_NEUTRAL, ROLL_CHANGE) if roll else (YAW_NEUTRAL, YAW_CHANGE)
    evaluated = outcome.reason in {"accepted", "motion", "cross_frame_identity"}
    values = [row.get(key) for row in outcome.frames[:2]]
    poses = [f"{label} {score_text(value, neutral, signed=True)}{unit}" for label, value in zip(("Start", "Response"), values)
             if measured(value)]
    state = "not_evaluated"
    if evaluated:
        if direction and len(poses) == 2:
            delta = directed_change(*values, direction, gesture)
            poses.append(f"Directed change {score_text(delta, minimum, signed=True)}{unit}")
            state = "failed" if outcome.reason == "motion" else "passed"
        else:
            state = "insufficient"
    rule = f"Start within ±{neutral}{unit}, then at least {minimum}{unit} toward the prompt" if direction else ""
    yield Check("Response", state, " · ".join(poses), rule)
    if pair_check:
        pair = outcome.pair_cosine
        state = "not_evaluated"
        if outcome.reason in {"accepted", "cross_frame_identity"}:
            state = ("failed" if outcome.reason == "cross_frame_identity" else "passed") if measured(pair) else "insufficient"
        detail = ""
        if outcome.reason == "motion":
            detail = ("Measured before motion stopped the attempt. No pair decision." if measured(pair)
                      else "No usable pair measurement. Motion stopped the attempt.")
        yield Check("Pair consistency", state,
                    f"{score_text(pair, PAIR_THRESHOLD)} cosine" if measured(pair) else "",
                    f"At least {PAIR_THRESHOLD:.2f}", detail)


def motion_summary(rows, gesture, direction):
    """Explain a motion rejection using the two measured poses and the issued prompt."""
    roll = gesture == "roll"
    key = "tilt_degrees" if roll else "yaw"
    if not direction or len(rows) != 2 or not all(measured(row.get(key)) for row in rows):
        return "We couldn’t measure the movement. Start facing forward and follow the new prompt."
    start, end = (row[key] for row in rows)
    change = directed_change(start, end, direction, gesture)
    if not roll:
        if abs(start) > YAW_NEUTRAL:
            return "Your head was already turned in the first photo. Start facing straight ahead."
        if change < 0:
            return "Your head turned the opposite way. Follow the new prompt using your own left and right."
        return "The turn was too small. Turn farther in the new prompt’s direction and hold still."

    if abs(start) > ROLL_NEUTRAL:
        angle = score_text(abs(start), ROLL_NEUTRAL, 1)
        return (f"Your starting tilt was {angle}°. Start within {ROLL_NEUTRAL}° of upright. "
                "Keep your eyes level for the first photo.")
    if change < 0:
        return (f"The tilt went the opposite way. The prompt pointed {direction}. "
                "On your next try, tilt the top of your head toward the new target.")
    angle = score_text(abs(change), ROLL_CHANGE, 1)
    return (f"Your tilt changed by {angle}° toward the {direction} edge of the preview. "
            f"The minimum is {ROLL_CHANGE}°. Tilt farther toward the new target and hold still.")


def explain(route, outcome, *, binding=None, direction=None, gesture=None, pair_check=False):
    """Use only the server-bound prompt and the stages actually reached in this request."""
    reason, rows = outcome.reason, outcome.frames
    checks = []
    if route == "enroll":
        state = {"enrolled": "passed", "enrollment_rejected": "failed", "invalid_input": "insufficient",
                 "invalid_template": "insufficient", "invalid_embedding": "insufficient",
                 "insufficient_accepted": "insufficient"}.get(reason, "unavailable")
        count = sum(row.get("reason") == "accepted" for row in rows)
        checks.append(Check("Enrollment", state, f"{count} qualifying photos" if rows else "",
                            f"At least {MIN_PHOTOS} required"))
        for i, row in enumerate(rows, 1):
            checks.extend(frame_checks(row, f"Photo {i}", True))
        return Explanation(reason, outcome.passed, outcome.messages[-1], tuple(checks))

    live = route == "challenge"
    if live:
        prompt = ("Tilt " if gesture == "roll" else "Turn ") + direction if direction else ""
        checks.append(Check("Challenge", binding or "unavailable", prompt,
                            "Valid one-use prompt and matching starting frame"))
    enrolled = "not_evaluated"
    if reason == "unknown_enrollment":
        enrolled = "failed"
    elif reason == "template_unavailable":
        enrolled = "unavailable"
    elif rows:
        enrolled = "passed"
    read = any("cosine" in row or row.get("reason") == "identity"
               or (row.get("reason") == "model_unavailable" and "score" in row) for row in rows)
    checks.append(Check("Enrollment", enrolled,
                        "Template loaded" if read else "Alias found" if enrolled == "passed" else ""))
    for i, slot in enumerate(("Start", "Response") if live else ("Photo",)):
        checks.extend(frame_checks(rows[i] if len(rows) > i else {}, slot, False))
    if live:
        checks.extend(response_checks(outcome, gesture, direction, pair_check))
    else:
        checks.append(Check("Response", "not_applicable", detail="A photo has no motion prompt."))

    summary = {
        "accepted": ("Both frames passed screening and matched the enrollment. The movement met the prompt."
                     if live else "The photo cleared screening and matched the enrollment."),
        "localization": "No usable face measurement. Identity could not be checked on this frame.",
        "synthetic_screen": "The image reached the synthetic screening boundary. Verification stopped here.",
        "identity": ("The face similarity fell below the required threshold."
                     if rows and measured(rows[-1].get("cosine")) else "Identity similarity could not be measured."),
        "cross_frame_identity": ("The two frames failed the additional similarity requirement."
                                 if measured(outcome.pair_cosine) else "The additional frame comparison was unavailable."),
    }.get(reason, outcome.messages[-1] if outcome.messages else "No further measurements available.")
    if live and reason == "motion":
        summary = motion_summary(rows, gesture, direction)
        checks.sort(key=lambda check: check.group != "Response")
    return Explanation(reason, outcome.passed, summary, tuple(checks))
