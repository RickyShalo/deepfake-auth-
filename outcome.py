"""Measurements shared by the verifier, result page and opt-in trial recorder."""
from dataclasses import dataclass, field


def score_text(value, boundary, decimals=4, *, signed=False):
    """Preserve extra digits when rounding could make a decision look like a tie."""
    magnitude = abs(value) if signed else value
    if round(magnitude, decimals) == round(boundary, decimals) and round(magnitude, decimals) != magnitude:
        return f"{value:+}" if signed else str(value)
    return f"{value:+.{decimals}f}" if signed else f"{value:.{decimals}f}"


@dataclass
class Outcome:
    reason: str
    messages: list[str]
    frames: list[dict] = field(default_factory=list)
    pair_cosine: float | None = None

    @property
    def passed(self):
        return self.reason in {"accepted", "enrolled"}
