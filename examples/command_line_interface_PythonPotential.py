from __future__ import annotations
import math
import traceback

from TransitionSolver.analysis.transition_analysis import TransitionAnalyser
from TransitionSolver.LegacyPythonModels.supercool_model import SMplusCubic
from TransitionSolver.LegacyPythonModels.analysable_potential import AnalysablePotential
from TransitionSolver.LegacyPythonModels.toy_model import ToyModel
from TransitionSolver.LegacyPythonModels.real_scalar_singlet_model_boltz import RealScalarSingletModel_Boltz
from TransitionSolver.LegacyPythonModels.real_scalar_singlet_model_ht import RealScalarSingletModel_HT
from TransitionSolver.LegacyPythonModels.BminusL import BminusL
from TransitionSolver.analysis.phase_structure import PhaseStructure
from TransitionSolver.analysis.phase_history_analysis import PhaseHistoryAnalyser
from TransitionSolver.analysis.transition_graph import Path
from TransitionSolver.analysis import phase_structure
from TransitionSolver.gws import GWAnalyser, lisa
from TransitionSolver.gws.analyser import extract_relevant_transitions
from TransitionSolver import read_phase_tracer
from typing import Type
import numpy as np
import subprocess
import json
import pathlib
import sys


def wall_velocity(value):
    """Require a finite, positive velocity no greater than the speed of light."""
    velocity = float(value)
    if not math.isfinite(velocity) or not 0 < velocity <= 1:
        raise ValueError('--vw must satisfy 0 < vw <= 1')
    return velocity


def existing_file(value):
    path = pathlib.Path(value)
    if not path.is_file():
        raise ValueError(f'File does not exist: {path}')
    return path


# Select both the templates and efficiencies for each source choice.
# Edit these choices to compare other GW templates.
GW_OPTIONS = {
    "sound-and-turbulence": {
        "sound_wave_template": "dbpl_sound_shell",
        "turbulence_template": "analytic_2009",
        "collision_template": None,
        "kappa_coll": 0.0,
        "kappa_turb": 0.05,
    },
    "collisions": {
        "sound_wave_template": None,
        "turbulence_template": None,
        "collision_template": "semi-analytic_2022",
        "kappa_coll": 1.0,
        "kappa_turb": 0.0,
    },
}


def writePhaseHistoryReport(fileName: str, paths: list[Path], phaseStructure: PhaseStructure) -> None:
    report = {}

    if len(phaseStructure.transitions) > 0:
        report['transitions'] = {str(t.ID): t.report() for t in phaseStructure.transitions}    
    if len(paths) > 0:
        report['paths'] = [p.report() for p in paths]
    report['valid'] = any([p.is_valid for p in paths])
    #report['analysisTime'] = analysisMetrics.analysisElapsedTime

    print('Writing report...')

    try:
        with open(fileName, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=4, default=str)
    except (json.decoder.JSONDecodeError, TypeError):
        print('We have a JSON serialisation error. The report is:')
        print(report)
        print('Failed to write report.')

    return report

def main(potentialClass: Type[AnalysablePotential], GWs: int, outputFolder: str, PT_script: str, PT_params: list[str],
        parameterPoint: list[float], bDebug: bool = False, bPlot: bool = False, bUseBoltzmannSuppression: bool =
        True, *, vw: float | None = None, gw_sources: str = 'sound-and-turbulence') -> None:
    if GWs not in (0, 1, 2, 3):
        raise ValueError('GW mode must be 0, 1, 2, or 3.')
    if gw_sources not in GW_OPTIONS:
        raise ValueError(f"GW sources must be one of {', '.join(GW_OPTIONS)}.")
    if vw is not None:
        vw = wall_velocity(vw)

    # Create the output folder if it doesn't exist already.
    pathlib.Path(str(pathlib.Path(outputFolder))).mkdir(parents=True, exist_ok=True)

    # Fit short inputs in Python once and pass the resulting coefficients to PhaseTracer.
    potential = None
    if potentialClass == SMplusCubic:
        potential = potentialClass(*parameterPoint, bUseBoltzmannSuppression=bUseBoltzmannSuppression)
        if len(parameterPoint) == 1:
            parameterPoint = potential.getParameterPoint()
    elif potentialClass in (RealScalarSingletModel_Boltz, RealScalarSingletModel_HT):
        count = 12 if potentialClass == RealScalarSingletModel_Boltz else 10
        potential = potentialClass(*parameterPoint[:count])
        if len(parameterPoint) == 5:
            parameterPoint = potential.getParameterPoint()
    # Save the parameter point for future reference (e.g. so we know what parameter point resulted in the reported phase
    # history). Also, we can have PhaseTracer construct the potential by reading the saved parameter point.
    np.savetxt(outputFolder + '/parameter_point.txt', np.array([parameterPoint]))

    # Load the relative path to PhaseTracer from the config file.
    try:
        with open('config/config_user.json', 'r') as f:
            config = json.load(f)
    except FileNotFoundError:
        traceback.print_exc()
        print('Unable to load configuration file.')
        sys.exit(1)

    try:
        PhaseTracer_directory = config['PhaseTracer_directory']
    except KeyError:
        print('Unable to load PhaseTracer directory from the configuration file.')
        sys.exit(1)

    try:
        windows = config['Windows']
    except KeyError:
        windows = False  # Just assume not Windows.

    if PhaseTracer_directory == '':
        sys.exit(1)

    # Call PhaseTracer to determine the phase structure of the potential. 'wsl' is the Windows Subsystem for Linux,
    # which is required because PhaseTracer does not run on Windows directly. The second element of the list is the
    # program name. The remaining elements are the input parameters for the specified program. The timeout (in seconds)
    # ensures that PhaseTracer cannot run indefinitely. stdout is routed to DEVNULL to suppress any print statements
    # from PhaseTracer. stderr is routed to STDOUT so that errors in PhaseTracer are printed here.
    command = (['wsl'] if windows else []) + [PhaseTracer_directory + f'bin/{PT_script}', outputFolder +
        '/parameter_point.txt', outputFolder] + PT_params
    if bDebug == True:
        print("Calling PhaseTracer with command ",  command)
    subprocess.call(command, timeout=60)#, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    # Load the phase structure saved by PhaseTracer.
    phaseStructure = read_phase_tracer(phase_tracer_file=outputFolder + '/phase_structure.dat')

    if not phaseStructure.paths:
        print('No valid transition path to the current phase of the Universe.')
        return

    if potential is None:
        if potentialClass == BminusL:
            potential = potentialClass(*parameterPoint[:6])
        else:
            potential = potentialClass(*parameterPoint[:5])

    # boolean value determines if we use the chapman Jouguet velocity of the vw passed
    # to analysePhaseHistory_supplied if True the vw passed to analysePhaseHistory_supplied
    # is not used
    bUseCJvw = True

    # Load and configure a PhaseHistoryAnalyser object.
    analyser = PhaseHistoryAnalyser(potential, phaseStructure)
    analyser.bDebug = bDebug
    analyser.bPlot = bPlot
    analyser.bReportAnalysis = bDebug
    analyser.bReportPaths = bDebug
    analyser.timeout_phaseHistoryAnalysis = 500

    origin = np.array([0, 0])
    vev = potential.approxZeroTMin()[0]
    # Analyse the phase history.
    # These legacy models are Python potentials; the PhaseTracer action backend
    # requires a C++ EffectivePotential::Potential.
    analyser.analyse(bubble_wall_velocity=vw, action_ct=True)

    # Write the phase history report. Again, this will be handled within PhaseHistoryAnalysis in a future version of the
    # code.
    report = writePhaseHistoryReport(outputFolder + '/phase_history.json', analyser.paths, phaseStructure)
    
    if GWs == 0:
        return
    if GWs == 3:
        candidates = report.get('transitions', {})
    else:
        candidates = extract_relevant_transitions(report) if report.get('paths') else {}
    transitions = {
        key: transition
        for key, transition in candidates.items()
        if transition.get('T_p') is not None
        and (GWs == 3 or transition.get('T_f') is not None)
        and (GWs != 1 or transition.get('decreasing_v_phys_p') is True)
    }
    if not transitions:
        print('No transitions meet the selected GW criteria.')
        return

    gw_analyser = GWAnalyser(
        potential, {**report, 'transitions': transitions}, phase_structure=phaseStructure,
        force_relevant=True, **GW_OPTIONS[gw_sources],
    )
    if GWs == 3:
        # Percolating candidates may belong to different cosmological histories.
        gw_report = {key: analysis.report(lisa) for key, analysis in gw_analyser.gws.items()}
    else:
        gw_report = gw_analyser.report(lisa)
    print(gw_report)

if __name__ == "__main__":
    import sys

    print(sys.argv)

    vw = None
    if '--vw' in sys.argv:
        index = sys.argv.index('--vw')
        try:
            vw = wall_velocity(sys.argv[index + 1])
        except (IndexError, ValueError):
            print('--vw requires a finite value satisfying 0 < vw <= 1.')
            sys.exit(1)
        del sys.argv[index:index + 2]

    gw_sources = 'sound-and-turbulence'
    if '--gw-sources' in sys.argv:
        index = sys.argv.index('--gw-sources')
        if index + 1 >= len(sys.argv) or sys.argv[index + 1] not in GW_OPTIONS:
            print(f"--gw-sources must be one of {', '.join(GW_OPTIONS)}.")
            sys.exit(1)
        gw_sources = sys.argv[index + 1]
        del sys.argv[index:index + 2]

    # Check that the user has included enough parameters in the run command.
    if len(sys.argv) < 5:
        print('Usage: command_line_interface_PythonPotential.py MODEL GW_MODE OUTPUT_FOLDER POINT '
              '[--vw VALUE] [--gw-sources {sound-and-turbulence,collisions}]')
        print('GW modes: 0 skips GWs. 1 selects completed transitions on valid paths with '
              'shrinking false-vacuum volume at percolation. 2 selects all completed '
              'transitions on valid paths. 3 reports each percolating transition separately.')
        print('Defaults: CJ wall velocity and sound waves plus turbulence.')
        sys.exit(1)

    modelLabel = sys.argv[1].lower()

    # Support model labels.
    modelLabels = ['toy', 'rss', 'rss_ht', 'smpluscubic', 'bminusl']
    # The AnalysablePotential subclass corresponding to a particular model label.
    models = [ToyModel, RealScalarSingletModel_Boltz, RealScalarSingletModel_HT, SMplusCubic, BminusL]
    # PhaseTracer script to run, specific to a particular model label.
    PT_scripts = ['run_ToyModel', 'run_RSS', 'run_RSS', 'run_supercool','run_BminusL']
    # Extra arguments to pass to PhaseTracer, specific to a particular model label.
    PT_paramArrays = [[], ['-boltz'], ['-ht'], ['-boltz'], []]
    _potentialClass = None
    _PT_script = ''
    _PT_params = []

    # Attempt to match the input model label to the supported model labels.
    for i in range(len(models)):
        if modelLabel == modelLabels[i]:
            _potentialClass = models[i]
            _PT_script = PT_scripts[i]
            _PT_params = PT_paramArrays[i]
            break

    if _potentialClass is None:
        print(f'Invalid model label: {modelLabel}. Valid model labels are: {modelLabels}')
        sys.exit(1)

    GWs = int(sys.argv[2])

    outputFolder = sys.argv[3]

    _parameterPoint = sys.argv[4]
    loadedParameterPoint = False

    # First, attempt to treat the parameter point as a file name.
    if len(_parameterPoint) > 3:
        if _parameterPoint[-4:] == '.txt':
            try:
                _parameterPoint = np.loadtxt(existing_file(_parameterPoint), ndmin=1)
                loadedParameterPoint = True
            except (OSError, ValueError) as error:
                print(f'Failed to load parameter file: {error}')
                sys.exit(1)

    # If the parameter point does not correspond to the name of a readable file, treat it as a list of parameter values.
    if not loadedParameterPoint:
        try:
            _parameterPoint = []
            for i in range(3, len(sys.argv)):
                _value = float(sys.argv[i])
                _parameterPoint.append(_value)
        except:
            print('Failed to load parameter point defined by:', ' '.join(sys.argv[2:]))
            sys.exit(1)

    main(_potentialClass, GWs, outputFolder, _PT_script, _PT_params, _parameterPoint,
         bDebug=False, bPlot=False, vw=vw, gw_sources=gw_sources)
