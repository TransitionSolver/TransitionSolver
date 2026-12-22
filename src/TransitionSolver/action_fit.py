"""Load bounded PhaseTracer action fits for a single model point."""

from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from numbers import Real
from pathlib import Path


def action_fit_context(potential, parameter_point, pt_settings, *, potential_settings=None):
    """Describe the inputs used to produce or consume a fit file."""
    if parameter_point is None or not isinstance(pt_settings, dict):
        raise ValueError("Action fits require the current parameter_point and pt_settings")
    point = [float(x) for x in parameter_point]
    if not point or not all(math.isfinite(x) for x in point):
        raise ValueError("Expected a finite parameter point for action fits")
    settings = deepcopy(potential_settings or {})
    for name in ("daisy_method", "xi", "renormalization_scale", "bUseBoltzmannSuppression", "useGSResummation"):
        getter = getattr(potential, f"get_{name}", None)
        if getter is not None:
            settings[name] = float(getter())
    cls = type(potential)
    return {
        "model": getattr(cls, "model_name", f"{cls.__module__}.{cls.__qualname__}"),
        "parameter_point": point,
        "pt_settings": deepcopy(pt_settings),
        "potential_settings": settings,
    }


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
    context: dict | None = field(default=None, repr=False, hash=False)

    def __post_init__(self):
        coefficients = tuple(self.coefficients)
        object.__setattr__(self, "coefficients", coefficients)
        if not coefficients or not all(
            isinstance(q, Real) and not isinstance(q, bool) and math.isfinite(q)
            for q in coefficients
        ):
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

    def validation_points(self, Tmin, Tmax, target):
        """Pick one interior point per third, favouring the nucleation window."""
        low = max(Tmin, self.T_min)
        high = min(Tmax, self.T_max)
        if low >= high:
            return []
        # Use cell centres to avoid the endpoints and space the probes apart.
        points = []
        cells = 21
        width = (high - low) / 3
        for section in range(3):
            candidates = []
            for i in range(cells):
                T = low + width * (section + (i + 0.5) / cells)
                S3 = self.evaluate(T)
                if S3 is None or not math.isfinite(S3 / T):
                    return []
                candidates.append((abs(S3 / T - target), T, S3))
            points.append(min(candidates))
        return [(T, S3) for _, T, S3 in sorted(points)]


def load_action_fits(path):
    """Read one model point's PhaseTracer fits, indexed by transition ID."""
    with Path(path).open() as stream:
        data = json.load(stream)
    fits = {}
    for entry in data["transitions"]:
        entry["context"] = data.get("context")
        fit = PhaseTracerActionFit(**entry)
        if fit.id in fits:
            raise ValueError(f"Duplicate action fit for transition {fit.id}")
        fits[fit.id] = fit
    return fits
