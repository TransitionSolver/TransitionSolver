"""Run a C++ potential with PhaseTracer action by default.

From the repository root, with TransitionSolver installed in your environment::

    python -m examples.command_line_interface_PT_Potential \
        RSS_BP 1 output/RSS/RSS_BP3_PT input/RSS/RSS_BP3.txt --vw 0.9

Omit --vw to use the CJ velocity. Add --action-ct to compare action solvers
while retaining the C++ potential. GW modes are 0 (none), 1 (sound waves and
turbulence), and 2 (collisions). Supply the C++ model name exactly as declared,
e.g. RSS_BP, ToyModel, or BminusL; its header must be named <model>.hpp.
Use --vw 1 with PT action and default PT settings to match the RSS benchmark
tests. The parameter files for BP9--BP13 are named RSS_new_BP1--RSS_new_BP5.txt.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


# Explicit source choices: mode 2 must enable a collision template as well as
# set its efficiency. These settings can be edited for other GW comparisons.
GW_OPTIONS = {
    1: {
        "sound_wave_template": "dbpl_sound_shell",
        "turbulence_template": "analytic_2009",
        "collision_template": None,
        "kappa_coll": 0.0,
        "kappa_turb": 0.05,
    },
    2: {
        "sound_wave_template": None,
        "turbulence_template": None,
        "collision_template": "semi-analytic_2022",
        "kappa_coll": 1.0,
        "kappa_turb": 0.0,
    },
}


def wall_velocity(value):
    """Require a finite, positive velocity no greater than the speed of light."""
    velocity = float(value)
    if not math.isfinite(velocity) or not 0 < velocity <= 1:
        raise argparse.ArgumentTypeError("--vw must satisfy 0 < vw <= 1")
    return velocity


def existing_file(value):
    path = Path(value)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"File does not exist: {path}")
    return path


def main(
    model, gw_mode, output_folder, point_file, *, vw=None, action_ct=False,
    pt_model_settings=None, pt_point_settings=None, pt_settings=(), force=False,
):
    """Trace phases, analyse the history, and optionally calculate GWs.

    All analysis stages use the selected C++ potential and the complete input
    point. ``vw=None`` selects the CJ prescription; a number fixes the velocity.
    """
    model_name = model
    if gw_mode not in (0, 1, 2):
        raise ValueError("GW mode must be 0, 1, or 2")
    if vw is not None:
        vw = wall_velocity(vw)
    point_file = existing_file(point_file)
    for settings_file in (pt_model_settings, pt_point_settings, *pt_settings):
        if settings_file is not None:
            existing_file(settings_file)

    # Import the analysis library after argument validation so --help and input
    # errors do not initialise the C++ interpreter.
    import numpy as np
    from TransitionSolver import build_phase_tracer, load_potential
    from TransitionSolver import read_phase_tracer, run_phase_tracer
    from TransitionSolver.analysis.phase_history_analysis import PhaseHistoryAnalyser
    from TransitionSolver.gws import GWAnalyser, lisa
    from TransitionSolver.settings import create_pt_settings
    from TransitionSolver.report import savejson

    point = np.loadtxt(point_file, ndmin=1)
    if point.ndim != 1 or point.size == 0 or not np.all(np.isfinite(point)):
        raise ValueError("Provide one nonempty point containing finite parameters")

    settings = create_pt_settings(
        pt_model_settings, pt_point_settings, model_name, point_file, *pt_settings
    )
    folder = Path(output_folder)
    folder.mkdir(parents=True, exist_ok=True)
    saved_point = folder / "parameter_point.txt"
    np.savetxt(saved_point, point[np.newaxis, :])
    settings_file = folder / "pt_settings.json"
    savejson(settings, settings_file)
    savejson({
        "model": model_name,
        "point_file": str(point_file.resolve()),
        "action_backend": "CosmoTransitions" if action_ct else "PhaseTracer",
        "vw": vw,
        "velocity_prescription": "CJ" if vw is None else "fixed",
        "gw_mode": gw_mode,
        "gw_settings": GW_OPTIONS.get(gw_mode),
    }, folder / "run_settings.json")

    header = f"{model_name}.hpp"
    print(f"Loading {model_name} C++ potential", flush=True)
    potential = load_potential(header, model_name)(point)
    executable = build_phase_tracer(header, model_name, force=force)

    print("Tracing phases with PhaseTracer", flush=True)
    raw_structure = run_phase_tracer(
        executable, saved_point, pt_settings_file=settings_file
    )
    (folder / "phase_structure.dat").write_text(raw_structure, encoding="utf-8")
    structure = read_phase_tracer(raw_structure)

    backend = "CosmoTransitions" if action_ct else "PhaseTracer"
    velocity = "CJ" if vw is None else f"fixed vw={vw}"
    print(f"Analysing phase history: {backend} action, {velocity}", flush=True)
    analyser = PhaseHistoryAnalyser(potential, structure)
    analyser.analyse(bubble_wall_velocity=vw, action_ct=action_ct)
    history = analyser.report()
    savejson(history, folder / "phase_history.json")
    print(f"Transition results saved to {folder}", flush=True)

    if gw_mode == 0:
        return history
    if not any(path["valid"] and path["transitions"] for path in history["paths"]):
        print("No relevant transition detected; skipping gravitational waves.")
        return history

    print("Calculating gravitational waves", flush=True)
    gw_analyser = GWAnalyser(
        potential, history, phase_structure=structure, **GW_OPTIONS[gw_mode]
    )
    gw_report = gw_analyser.report(lisa)
    savejson(gw_report, folder / "gw.json")
    print(json.dumps(gw_report, indent=2))
    return history


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model",
                        help="C++ model name, e.g. RSS_BP, ToyModel, or BminusL (case sensitive)")
    parser.add_argument("gw_mode", type=int, choices=(0, 1, 2),
                        help="0: no GWs; 1: sound waves and turbulence; 2: collisions")
    parser.add_argument("output_folder", type=Path)
    parser.add_argument("point_file", type=existing_file)
    parser.add_argument("--vw", type=wall_velocity,
                        help="Fixed wall velocity, 0 < vw <= 1; default: CJ velocity")
    parser.add_argument("--action-ct", action="store_true",
                        help="Use CT action with the same C++ potential; default: PT action")
    parser.add_argument("--pt-model-settings", type=existing_file,
                        help="Override the model's default PhaseTracer settings file")
    parser.add_argument("--pt-point-settings", type=existing_file,
                        help="Override the automatic <point>.pt.json settings file")
    parser.add_argument("--pt-settings", type=existing_file, action="append", default=[],
                        help="Extra PT settings applied last; repeat to merge files in order")
    parser.add_argument("--force", action="store_true",
                        help="Recompile the PhaseTracer executable")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(**vars(parse_args()))
