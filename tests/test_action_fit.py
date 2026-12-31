import json
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner

from TransitionSolver import PhaseTracerActionFit, action, action_fit_context, find_phase_history, load_action_fits
from TransitionSolver.action_fit import HybridAction
from TransitionSolver.analysis.phase_history_analysis import PhaseHistoryAnalyser
from TransitionSolver.analysis.phase_structure import Phase, PhaseStructure, Transition, TransitionProperties
from TransitionSolver.analysis.transition_analysis import ActionSampler, TransitionAnalyser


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


def single_transition():
    return PhaseStructure(
        phases=[
            Phase(0, np.array([[0., 0., 0.], [12., 0., 0.]])),
            Phase(1, np.array([[0., -1., 1.], [10., 0., 1.]])),
        ],
        transitions=[Transition(np.array([0, 1, 10., 0, 0, 0]))],
        paths=[[0]],
    )


def test_cli_rejects_conflicting_action_options(tmp_path):
    from TransitionSolver.cli import cli

    point = tmp_path / "point.txt"
    fits = tmp_path / "fits.json"
    point.write_text("unused")
    fits.write_text("unused")
    result = CliRunner().invoke(cli, [
        "--model", "RSS_BP", "--point", str(point), "--action-ct", "--action-fits", str(fits),
    ])
    assert result.exit_code == 2
    assert "--action-ct and --action-fits are mutually exclusive" in result.output


@pytest.mark.parametrize("curves", [{}, {0: fit()}])
def test_api_rejects_conflicting_action_options(curves):
    with pytest.raises(ValueError, match="action_ct=True and action_fits are mutually exclusive"):
        find_phase_history(None, single_transition(), action_ct=True, action_fits=curves)


def test_analyser_rejects_conflicting_action_options():
    analyser = PhaseHistoryAnalyser(None, single_transition(), action_fits={})
    with pytest.raises(ValueError, match="action_ct=True and action_fits are mutually exclusive"):
        analyser.analyse(action_ct=True)


@pytest.mark.parametrize("change", [
    {"model": "another_model"},
    {"parameter_point": [2.]},
    {"pt_settings": {"phase_finder": {"seed": 1}}},
    {"potential_settings": {"xi": 1.}},
])
def test_fit_file_context(tmp_path, change):
    potential = SimpleNamespace(get_xi=lambda: 0.)
    context = action_fit_context(potential, [1.], {})
    path = tmp_path / "fits.json"
    path.write_text(json.dumps({"context": context | change, "transitions": [vars(fit())]}))
    with pytest.raises(ValueError, match="context does not match"):
        find_phase_history(
            potential, single_transition(), action_fits=load_action_fits(path),
            parameter_point=[1.], pt_settings={},
        )


def test_unverified_curve_falls_back():
    with pytest.warns(RuntimeWarning, match="no fit context"):
        analyser = PhaseHistoryAnalyser(None, single_transition(), action_fits={0: fit()})
    assert analyser.action_fits == {}


@pytest.mark.parametrize("with_partner_fit", [False, True])
def test_hybrid_rejects_only_active_symmetry_partners(monkeypatch, with_partner_fit):
    potential = SimpleNamespace(minimum_temperature=0., get_temperature_scale=lambda: 10.)
    structure = single_transition()
    structure.transitions.append(Transition(np.array([0, 1, 10., 1, 1, 0])))
    context = action_fit_context(potential, [1.], {})
    curves = {0: fit(context=context)}
    if with_partner_fit:
        curves[1] = fit(id=1, key=1, context=context)
    analysed = []

    def analyse(self):
        analysed.append(self.action_evaluator)
        self.properties.T = []

    monkeypatch.setattr(TransitionAnalyser, "analyse", analyse)
    with pytest.raises(NotImplementedError, match=r"transition 1 .*key=1"):
        find_phase_history(potential, structure, action_fits=curves, parameter_point=[1.], pt_settings={})
    assert len(analysed) == 1
    assert analysed[0].fit == curves[0]

    analysed.clear()
    find_phase_history(potential, structure)
    assert analysed == [None, None]


@pytest.mark.parametrize("hybrid_first", [True, False])
def test_reusing_phase_structure(monkeypatch, tmp_path, hybrid_first):
    potential = SimpleNamespace(minimum_temperature=0., get_temperature_scale=lambda: 10.)
    structure = single_transition()
    context = action_fit_context(potential, [1.], {})
    path = tmp_path / "fits.json"
    path.write_text(json.dumps({"context": context, "transitions": [vars(fit())]}))
    curves = load_action_fits(path)
    calls = []

    def analyse(self):
        assert self.properties.T_p is None
        calls.append(self.action_evaluator)
        self.properties.T = [5.]
        self.properties.T_p = 5. if self.action_evaluator is not None else 4.
        self.properties.T_f = 3.

    monkeypatch.setattr(TransitionAnalyser, "analyse", analyse)
    modes = [hybrid_first, not hybrid_first, True, False]
    reports = [
        find_phase_history(
            potential, structure, action_fits=curves if hybrid else None,
            parameter_point=[1.], pt_settings={},
        )["transitions"]["0"]
        for hybrid in modes
    ]
    # As on main, the second direct run reuses the first direct result.
    assert [e is not None for e in calls] == modes[:-1]
    first, second = [e for e in calls if e is not None]
    assert first is not second
    assert first.usage is not second.usage
    assert structure.transitions[0].properties.T_p == 4.
    for hybrid, report in zip(modes, reports):
        assert report["T_p"] == (5. if hybrid else 4.)
        assert ("action_fit_usage" in report) == hybrid


def test_empty_fit_mapping_keeps_hybrid_state_local(monkeypatch):
    potential = SimpleNamespace(minimum_temperature=0., get_temperature_scale=lambda: 10.)
    structure = single_transition()
    analyser = PhaseHistoryAnalyser(potential, structure, action_fits={})

    def analyse(self):
        assert self.action_evaluator.fit is None
        sampler = ActionSampler(self, 80, 200, 3)
        assert sampler.evaluate_action(5.) == 42.
        self.properties.T = [5.]

    monkeypatch.setattr(TransitionAnalyser, "analyse", analyse)
    monkeypatch.setattr(ActionSampler, "_field_configurations", lambda self, T: ([0.], [1.]))
    monkeypatch.setattr(action, "action_pt", lambda *args, **kwargs: 42.)
    for _ in range(2):
        analyser.analyse()
        report = analyser.report()["transitions"]["0"]
        assert report["action_fit_usage"]["direct_no_fit"] == 1
        assert not structure.transitions[0].properties.analysed
        assert "action_fit_usage" not in structure.transitions[0].properties


def make_sampler(curve, *, action_ct=False, hybrid=True):
    potential = SimpleNamespace(
        minimum_temperature=0., get_field_scale=lambda: 1., get_temperature_scale=lambda: 10.,
    )
    transition = single_transition().transitions[0]
    fits = {0: curve} if curve is not None else {}
    evaluator = HybridAction.for_transition(transition, fits) if hybrid else None
    analyser = TransitionAnalyser(
        potential, transition.properties,
        fromPhase=SimpleNamespace(T=[0., 10.], find_phase_at_t=lambda *_: np.array([0.])),
        toPhase=SimpleNamespace(T=[0., 10.], find_phase_at_t=lambda *_: np.array([1.])),
        ground_state_energy_density=0., action_ct=action_ct, action_evaluator=evaluator,
    )
    return ActionSampler(analyser, 80, 200, 3, action_ct=analyser.action_ct)


@pytest.mark.parametrize("action_ct", [False, True])
def test_nonhybrid_uses_configured_solver(monkeypatch, action_ct):
    sampler = make_sampler(None, action_ct=action_ct, hybrid=False)
    monkeypatch.setattr(action, "action_ct", lambda *a, **kw: 10.)
    monkeypatch.setattr(action, "action_pt", lambda *a, **kw: 20.)
    assert sampler.evaluate_action(5.) == (10. if action_ct else 20.)


@pytest.mark.parametrize("action_ct", [False, True])
@pytest.mark.parametrize(("curve", "T", "source", "expected"), (
    (fit(), 5.0, "fitted", 0.6),
    (fit(), 9.0, "direct_outside_fit", 42.0),
    (None, 5.0, "direct_no_fit", 42.0),
    (fit(coefficients=(-1.0,)), 5.0, "direct_invalid_fit", 42.0),
))
def test_action_sampler_routes_and_counts(curve, T, source, expected, action_ct, monkeypatch):
    sampler = make_sampler(curve, action_ct=action_ct)
    assert sampler.action_ct is action_ct
    usage = sampler.transitionAnalyser.properties.action_fit_usage
    comparisons = []

    def direct(potential, temperature, *args, **kwargs):
        comparisons.append(temperature)
        if source == "fitted":
            return curve.evaluate(temperature)
        return 42.0

    monkeypatch.setattr(action, "action_pt", direct)
    monkeypatch.setattr(action, "action_ct", lambda *a, **kw: pytest.fail("Hybrid called CosmoTransitions"))
    assert sampler.evaluate_action(T) == pytest.approx(expected)
    assert usage[source] == 1
    if source == "fitted":
        assert sampler.evaluate_action(6.) == pytest.approx(curve.evaluate(6.))
        assert len(set(comparisons)) == len(comparisons) == usage["direct_validation"] == 3
    else:
        assert comparisons == [T]
        assert usage["direct_validation"] == 0


@pytest.mark.parametrize("bad_value", [None, np.nan, 0., -1., 127.33])
def test_failed_validation_disables_whole_curve(monkeypatch, bad_value):
    # This polynomial gives S3/T = 140 at every temperature.
    sampler = make_sampler(fit(coefficients=(0., 14000., -2800., 140.)))
    usage = sampler.transitionAnalyser.properties.action_fit_usage
    calls = []

    def direct(potential, T, *args, **kwargs):
        calls.append(T)
        if len(calls) == 1:
            return 140. * T
        if len(calls) == 2:
            return None if bad_value is None else bad_value * T
        return 127.33 * T

    monkeypatch.setattr(action, "action_pt", direct)
    for T in (4., 5.):
        assert sampler.evaluate_action(T) == pytest.approx(127.33 * T)
    assert usage["fitted"] == 0
    assert usage["direct_validation"] == usage["direct_rejected_fit"] == 2
    assert len(calls) == 4


def test_cpp_error_during_validation_rejects_fit_only(monkeypatch, caplog):
    curve = fit()
    sampler = make_sampler(curve, action_ct=True)
    usage = sampler.transitionAnalyser.properties.action_fit_usage
    cpp_error = action.cppyy.gbl.std.runtime_error
    calls = []

    def direct(potential, T, *args, **kwargs):
        calls.append(T)
        if len(calls) == 1:
            return curve.evaluate(T)
        if len(calls) == 2:
            raise cpp_error("failed probe")
        if T == 6.:
            raise cpp_error("failed request")
        return 42.

    monkeypatch.setattr(action, "action_pt", direct)
    monkeypatch.setattr(action, "action_ct", lambda *a, **kw: pytest.fail("Hybrid called CosmoTransitions"))
    assert sampler.evaluate_action(4.) == 42.
    assert f"validation failed at T={calls[1]:g}" in caplog.text
    assert "failed probe" in caplog.text
    with pytest.raises(cpp_error, match="failed request"):
        sampler.evaluate_action(6.)
    assert calls[2:] == [4., 6.]
    assert usage["fitted"] == 0
    assert usage["direct_validation"] == usage["direct_rejected_fit"] == 2
