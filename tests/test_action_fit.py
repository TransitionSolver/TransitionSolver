import json
from types import SimpleNamespace

import numpy as np
import pytest

from TransitionSolver import PhaseTracerActionFit, load_action_fits
from TransitionSolver.analysis.phase_history_analysis import PhaseHistoryAnalyser
from TransitionSolver.analysis.phase_structure import TransitionProperties
from TransitionSolver.analysis.transition_analysis import ActionSampler


def fit(**overrides):
    return PhaseTracerActionFit(**(
        dict(id=0, key=0, false_phase=0, true_phase=1, T_c=10.0,
             T_min=2.0, T_max=8.0, coefficients=(5.0, 2.0))
        | overrides
    ))


def test_fit_units_and_domain():
    curve = fit()
    assert curve.evaluate(5.0) == pytest.approx(0.6)
    assert curve.evaluate(2.0) == pytest.approx(9 / 64)
    assert curve.evaluate(8.0) == pytest.approx(21 / 4)
    for T in (0.0, 1.99, 8.01, 10.0, np.nan):
        assert curve.evaluate(T) is None


@pytest.mark.parametrize("overrides", (
    {"T_max": 10.0}, {"T_min": -1.0}, {"coefficients": (float("nan"),)},
))
def test_invalid_fit(overrides):
    with pytest.raises(ValueError):
        fit(**overrides)


def test_load_and_reject_mismatched_transition(tmp_path):
    path = tmp_path / "fits.json"
    path.write_text(json.dumps({"transitions": [vars(fit())]}))
    fits = load_action_fits(path)
    assert fits == {0: fit()}
    transition = SimpleNamespace(
        ID=0, key=1, false_phase=0, true_phase=1,
        properties=TransitionProperties(T_c=10.0),
    )
    with pytest.raises(ValueError, match="does not match phase structure"):
        PhaseHistoryAnalyser(None, SimpleNamespace(transitions=[transition]), action_fits=fits)


@pytest.mark.parametrize(("curve", "T", "source", "expected"), (
    (fit(), 5.0, "fitted", 0.6),
    (fit(), 9.0, "direct_outside_fit", 42.0),
    (None, 5.0, "direct_no_fit", 42.0),
    (fit(coefficients=(-1.0,)), 5.0, "direct_invalid_fit", 42.0),
))
def test_action_sampler_routes_and_counts(curve, T, source, expected, monkeypatch):
    usage = dict(fitted=0, direct_no_fit=0, direct_outside_fit=0, direct_invalid_fit=0)
    analyser = SimpleNamespace(
        potential=SimpleNamespace(get_field_scale=lambda: 1.0),
        fromPhase=SimpleNamespace(find_phase_at_t=lambda *_: np.array([0.0])),
        toPhase=SimpleNamespace(find_phase_at_t=lambda *_: np.array([1.0])),
        Tmin=0.0, Tmax=10.0,
        action_fit=curve,
        properties=TransitionProperties(action_fit_usage=usage),
    )
    sampler = ActionSampler(analyser, 80, 200, 3)
    comparisons = []

    def direct(*args):
        comparisons.append(args)
        return 42.0

    monkeypatch.setattr(sampler, "evaluate_action_supplied", direct)
    assert sampler.evaluate_action(T) == pytest.approx(expected)
    assert len(comparisons) == (0 if source == "fitted" else 1)
    assert sum(usage.values()) == usage[source] == 1
