"""Load, validate and use PhaseTracer action fits for a single model point."""

from copy import copy, deepcopy
from dataclasses import dataclass, field
import json
import logging
import math
from numbers import Real
from pathlib import Path
import warnings

from . import action
from .analysis.phase_structure import TransitionProperties


logger = logging.getLogger(__name__)
MAX_FIT_EXPONENT_ERROR = 1.0  # Absolute error in S3/T at a validation point.


def validate_action_options(action_ct, action_fits):
    if action_ct and action_fits is not None:
        raise ValueError("action_ct=True and action_fits are mutually exclusive.")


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


def prepare_action_fits(fits, potential, phase_structure, parameter_point, pt_settings, potential_settings):
    """Match curves to this run. An empty mapping still requests hybrid evaluation."""
    if fits is None:
        return None

    transitions = {t.ID: t for t in phase_structure.transitions}
    verified = {}
    context = None
    for transition_id, fit in fits.items():
        if transition_id not in transitions or not fit.matches(transitions[transition_id]):
            raise ValueError(f"Action fit does not match phase structure for transition {transition_id}")
        if fit.context is None:
            warnings.warn(
                f"Transition {transition_id} has no fit context. Using the direct solver.",
                RuntimeWarning, stacklevel=3,
            )
            continue
        if context is None:
            context = action_fit_context(
                potential, parameter_point, pt_settings, potential_settings=potential_settings,
            )
        if fit.context != context:
            raise ValueError(f"Action fit context does not match the current run for transition {transition_id}")
        verified[transition_id] = fit
    return verified


def prepare_hybrid_structure(phase_structure):
    """Share phase data and paths, but start each hybrid history with fresh results."""
    structure = copy(phase_structure)
    structure.transitions = [copy(t) for t in phase_structure.transitions]
    for transition in structure.transitions:
        properties = transition.properties
        transition.properties = TransitionProperties(
            analysed=False, T_c=properties.T_c, subcritical=properties.subcritical,
        )
    return structure


class HybridAction:
    """Evaluate S3 for one transition, using PhaseTracer for checks and fallback."""

    def __init__(self, fit):
        self.fit = fit
        self.accepted = None
        self.usage = dict(
            fitted=0, direct_no_fit=0, direct_outside_fit=0, direct_invalid_fit=0,
            direct_validation=0, direct_rejected_fit=0,
        )

    @classmethod
    def for_transition(cls, transition, fits):
        # Direct checks and fallback use the untransformed phase endpoints.
        if transition.key != 0:
            raise NotImplementedError(
                f"Hybrid action evaluation cannot analyse transition {transition.ID} "
                f"with symmetry key={transition.key:g}. Only key=0 is supported."
            )
        evaluator = cls(fits.get(transition.ID))
        transition.properties.action_fit_usage = evaluator.usage
        return evaluator

    def _validate(self, sampler):
        """Check the curve before the first fitted sample enters the integration."""
        target = 0.5 * (sampler.minSonTThreshold + sampler.maxSonTThreshold)
        points = self.fit.validation_points(sampler.Tmin, sampler.Tmax, target)
        if not points:
            return False
        for T, fitted in points:
            try:
                vacua = sampler._field_configurations(T)
                self.usage["direct_validation"] += 1
                direct = action.action_pt(sampler.potential, T, *vacua, **sampler.pd_settings)
            except (RuntimeError, ValueError, ArithmeticError, action.cppyy.gbl.std.runtime_error) as exc:
                logger.warning("Action fit validation failed at T=%g: %s", T, exc)
                return False
            if direct is None or not math.isfinite(direct) or direct <= 0:
                return False
            if abs(fitted - direct) / T > MAX_FIT_EXPONENT_ERROR:
                logger.warning("Rejecting action fit at T=%g: fitted S3/T=%g, direct=%g", T, fitted / T, direct / T)
                return False
        return True

    def _fitted_action(self, sampler, T):
        if self.fit is None:
            self.usage["direct_no_fit"] += 1
            return None
        if not self.fit.contains(T):
            self.usage["direct_outside_fit"] += 1
            return None
        value = self.fit.evaluate(T)
        if value is None:
            self.usage["direct_invalid_fit"] += 1
            return None
        if self.accepted is None:
            self.accepted = self._validate(sampler)
        if not self.accepted:
            self.usage["direct_rejected_fit"] += 1
            return None
        self.usage["fitted"] += 1
        return value

    def evaluate(self, sampler, T, vacua):
        """Return S3 and propagate any direct solver error at the requested T."""
        fitted = self._fitted_action(sampler, T)
        if fitted is not None:
            return fitted
        return action.action_pt(sampler.potential, T, *vacua, **sampler.pd_settings)
