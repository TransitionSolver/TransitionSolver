"""Load bounded PhaseTracer action fits for a single model point."""

from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class PhaseTracerActionFit:
    """A fit to S3(T) * (T_c - T)**2 with coefficients in ascending powers of T."""

    id: int
    key: int
    false_phase: int
    true_phase: int
    T_c: float
    T_min: float
    T_max: float
    coefficients: tuple[float, ...]

    def __post_init__(self):
        coefficients = tuple(self.coefficients)
        object.__setattr__(self, "coefficients", coefficients)
        if not coefficients or not all(math.isfinite(q) for q in coefficients):
            raise ValueError(f"Invalid action fit coefficients for transition {self.id}")
        if not (0 < self.T_min < self.T_max < self.T_c < math.inf):
            raise ValueError(f"Invalid action fit temperature range for transition {self.id}")

    def matches(self, transition):
        return (
            (self.id, self.key, self.false_phase, self.true_phase)
            == (transition.ID, transition.key, transition.false_phase, transition.true_phase)
            and math.isclose(self.T_c, transition.properties.T_c, rel_tol=1e-9)
        )

    def contains(self, T):
        return self.T_min <= T <= self.T_max

    def evaluate(self, T):
        """Return S3 in GeV within the retained temperature range, or None."""
        if not self.contains(T):
            return None
        numerator = 0.0
        for coefficient in reversed(self.coefficients):
            numerator = numerator * T + coefficient
        delta_t = self.T_c - T
        value = numerator / delta_t / delta_t
        return value if math.isfinite(value) and value > 0 else None


def load_action_fits(path):
    """Read one model point's PhaseTracer fits, indexed by transition ID."""
    with Path(path).open() as stream:
        entries = json.load(stream)["transitions"]
    fits = {}
    for entry in entries:
        fit = PhaseTracerActionFit(**entry)
        if fit.id in fits:
            raise ValueError(f"Duplicate action fit for transition {fit.id}")
        fits[fit.id] = fit
    return fits
