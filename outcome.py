"""Measurements shared by the verifier, result page and opt-in trial recorder."""
from dataclasses import dataclass, field


@dataclass
class Outcome:
    reason: str
    messages: list[str]
    frames: list[dict] = field(default_factory=list)
    pair_cosine: float | None = None

    @property
    def passed(self):
        return self.reason in {"accepted", "enrolled"}
