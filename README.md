<h1 align="center">
TransitionSolver
</h1>

<div align="center">
<i>Solve properties of first-order phase transitions and predict their gravitational wave spectrum in scalar-field theories</i>
</div>
<br>
<div align="center">
<img alt="GitHub License" src="https://img.shields.io/github/license/TransitionSolver/TransitionSolver">
</div>
<br>

**TransitionSolver** is a Python3 software package for solving properties of cosmological phase transitions and plotting the gravitational wave spectrum for Standard Model extensions with any number of scalar fields.

# Installation 

`TransitionSolver` requires `PhaseTracer` v2.2.2 or newer, which has several dependencies. On Ubuntu/debian-based systems, the dependencies may be installed by
```bash
sudo apt install git cmake libalglib-dev libnlopt-cxx-dev libeigen3-dev libboost-filesystem-dev libboost-log-dev libgsl-dev
```
See [here](https://github.com/PhaseTracer/PhaseTracer#requirements) for further installation instructions and the requirements for running `PhaseTracer`.

You can then install `TransitionSolver` by
```bash
pipx install git+https://github.com/TransitionSolver/TransitionSolver
```
This may require e.g.
```
sudo apt install python3-pipx
```
This installs `PhaseTracer` in `$HOME/.TransitionSolver`. To use an alternative version or installation of `PhaseTracer`, you can
```bash
export PHASETRACER=/path/to/your/phasetracer
```

CosmoTransitions is optional. To use CT action or the legacy Python potentials,
install `cosmoTransitions` in the same environment, or install TransitionSolver
with the `ct` extra (`pip install '.[ct]'` from a repository checkout).
For a pipx installation, use `pipx inject TransitionSolver cosmoTransitions`.

# Command line interface

TransitonSolver can be ran at the command-line. See:

```bash
$ ts --help
Usage: ts [OPTIONS]

  Run TransitionSolver on a particular model and point

  Example usage:

  ts --model RSS_BP --point input/RSS/RSS_BP1.txt

Options:
  --model TEXT                    Model name  [required]
  --model-header PATH             Model header-file
  --model-lib PATH                Library for model if not header-only
  --model-namespace TEXT          Namespace for model
  --point PATH                    Parameter point file  [required]
  --vw FLOAT RANGE                Bubble wall velocity  [x>=0.0]
  --detector [LISA|LISA_SNR_10]   Gravitational wave detector
  --pta [NANOGrav|PPTA|EPTA]      Pulsar Timing Array
  --show / --no-show              Whether to show plots
  --level [debug|info|warning|error|critical]
                                  Logging level
  --force                         Force recompilation
  --action-ct                     Use CosmoTransitions for action
  --pt-model-settings PATH        JSON file of PhaseTracer settings for this
                                  model
  --pt-point-settings PATH        JSON file of PhaseTracer settings for this
                                  point (overrides model settings)
  --pt-settings PATH              Extra JSON PhaseTracer settings overrides
                                  (applied last). Can be repeated.
  --folder TEXT                   Custom name of output folder
  --transitions-only              Stop after saving the transition analysis
  --temperature-scan              Scan GWs over all valid saved temperatures
  --temperature-uncertainty       Save sampled prediction ranges from near percolation to completion
  --include-all-transitions-with-perc-temp
                                  Also calculate GWs for every transition with T_p
  --help                          Show this message and exit.
```
For example, try
```bash
ts --model RSS_BP --point input/RSS/RSS_BP1.txt
```
You can pass a model and model header file etc, and parameter point.

Pass `--temperature-scan` to save `gw_temperature_scan.json` and one `gw_temperature_scan_transition_<id>.pdf` plot per transition. The scan uses the full saved temperature history for which the mean bubble separation is finite and positive.

Pass `--temperature-uncertainty` to save `gw_temperature_uncertainty.json`. For each completed transition, this reports the minimum and maximum sampled predictions between (the first downward crossing of) false-vacuum fraction $P_f=0.9$ and the completion temperature $T_f$, including evaluations at the interval endpoints when necessary. These are sampled numerical ranges, not continuously optimised extrema.

## Gravitational-wave post-processing

Transition analysis and GW prediction can be run separately:

```bash
ts --model RSS_BP --point input/RSS/RSS_BP1.txt \
  --transitions-only --folder RSS_BP1
ts-gw RSS_BP1 --detector LISA
```

The transition-only run saves a copy of the input point as `parameter_point.txt`, alongside `tr.json` and `phasetracer.txt`. `ts-gw` reconstructs the potential and phase structure from these files, without rerunning PhaseTracer or the transition analysis. It accepts the same detector, PTA, temperature-scan and temperature-uncertainty options used for the immediate GW calculation.

## Transition selection and warnings

The following rules apply equally to `ts` and `ts-gw`. By default, both calculate GWs only for transitions on valid cosmological paths whose physical false-vacuum volume is decreasing at $T_p$. Transitions must have both $T_p$ and $T_f$ to form these paths. The GW filter does not change the phase history or its completion criterion.

Pass `--include-all-transitions-with-perc-temp` to either command to also calculate a diagnostic GW prediction for every transition that has a conventional percolation temperature $T_p$, including transitions without $T_f$ or whose physical false-vacuum volume is not decreasing at $T_p$. For example, when post-processing:

```bash
ts-gw RSS_BP1 --include-all-transitions-with-perc-temp
```

The same option can be used during the initial run:

```bash
ts --model RSS_BP --point input/RSS/RSS_new_BP4.txt \
  --include-all-transitions-with-perc-temp --folder RSS_new_BP4
```

The existence of $T_p$, defined through a false-vacuum-fraction threshold, does not by itself establish true physical percolation in an expanding Universe. With `--include-all-transitions-with-perc-temp` enabled, both `ts` and `ts-gw` check the physical false-vacuum-volume diagnostics saved in `tr.json` and record warnings in both the terminal and GW JSON output.

If the physical false-vacuum volume is not decreasing at $T_p$ but begins decreasing later, the warning is:

> The physical false-vacuum volume is not decreasing at T_p. Cosmic expansion may therefore prevent true percolation, where bubbles collide across space, making significant GW production questionable. The physical false-vacuum volume does, however, begin decreasing later in the analysed evolution, and this could be investigated in more detail.

If no temperature at which it begins decreasing was found in the analysed range, the warning is:

> The physical false-vacuum volume is not decreasing at T_p, and no temperature at which it begins decreasing was found in the analysed range. Cosmic expansion is at least keeping pace with conversion of the false vacuum, so true percolation and widespread bubble collisions are not expected in this range. Global completion cannot occur while this persists. The results of the GW analysis here are then not reliable and significant gravitational wave signals are not expected.

With this option, transitions with $T_p$ but no completion temperature $T_f$ receive a standard GW calculation at $T_p$. A requested temperature-uncertainty scan is skipped for those transitions because the scan has no completion-temperature endpoint. Additional transitions that do not belong to valid paths are saved under `transitions_with_perc_temp/transition_<id>/`.

A single temperature can be evaluated from Python with `analyser.transition_at_temperature(transition_id, temperature)`; temperatures must lie between $T_c$ and $T_f$.

# Use as a library and scanning

For a simple positional-argument script using a C++ potential and
PhaseTracer action, run from the repository root in an environment where
TransitionSolver is installed:

```bash
python -m examples.command_line_interface \
  RSS_BP 1 output/RSS/RSS_BP3_PT input/RSS/RSS_BP3.txt --vw 0.9
```

Omit `--vw` to use the CJ velocity, or supply `0 < vw <= 1` to fix it.
Add `--action-ct` to use CosmoTransitions action with the same C++ potential.
The GW argument is `0` to skip GWs, `1` for completed transitions on valid paths
with shrinking false-vacuum volume at percolation, `2` for all completed transitions
on valid paths, or `3` to report every percolating transition separately.
The default sources are sound waves and turbulence. Pass `--gw-sources collisions`
to calculate the collision contribution instead. Supply the case-sensitive C++ model
name. The script loads the matching `<model>.hpp` header. It saves `parameter_point.txt`,
`phase_structure.dat`, `phase_history.json`, and
`gw.json` when relevant, plus the resolved `pt_settings.json` and
`run_settings.json`. PhaseTracer settings follow the same precedence as `ts`:
model defaults, `<point>.pt.json`, then repeated `--pt-settings` files.

Other ready-to-use models include:

```bash
python -m examples.command_line_interface \
  ToyModel 1 output/Toy/Toy_BP1_PT input/Toy/Toy_BP1.txt
python -m examples.command_line_interface \
  BminusL 1 output/BminusL/BmLTestPoint2_PT input/BminusL/BmLTestPoint2.txt
```

RSS_BP takes twelve parameters; ToyModel accepts two or four; BminusL takes
six model parameters. Parameter counts are checked by the C++ constructors.
ToyModel uses an upper tracing temperature of 140, as in its old runner.
For Toy BP1, the CJ calculation encounters invalid sound speeds and falls back
to `vw=1`; its GW report has zero kinetic energy fraction.
The first `BmLTestPoint.txt` currently produces NaN PT actions and fails during
history analysis; the example above uses the working second point.

To match the RSS PT-action benchmark tests exactly, use fixed `--vw 1`:

```bash
python -m examples.command_line_interface \
  RSS_BP 1 output/RSS/RSS_BP3_PT input/RSS/RSS_BP3.txt --vw 1
```

The input files already contain the exact benchmark parameter vectors. BP9–BP13
use the existing `RSS_new_BP1.txt`–`RSS_new_BP5.txt` files. The benchmark-matching
run uses `RSS_BP.hpp`, the default `PT_settings_RSS_BP.json`, and PT action.
GW fixtures named `rss_bp*_gw.json` use the older CT-action phase histories;
GW comparisons for PT action must use a PT-action history on both sides.
The end-to-end equivalence checks for all thirteen points can be run with:

```bash
python -m pytest tests/test_pt_example_benchmarks.py -q
```

You can use `TransitionSolver` inside a parameter scan. To do so, you need to install `TransitionSolver` as a library (perhaps inside a virtual envrionment)
```bash
pip install git+https://github.com/TransitionSolver/TransitionSolver
```
Then see the example `scan.py` for example usage. In that example, we perform a scan in the real scalar singlet (RSS) model.

# Defining a model

`TransitionSolver` uses models written in C++ in `PhaseTracer`. A new model should implement either a `Potential` or `OneLoopPotential` base class.

# Legacy Python potentials

The legacy models are in `src/TransitionSolver/LegacyPythonModels/`.

The Python-potential example requires CosmoTransitions (see Installation) and
uses CT action with the legacy PhaseTracer runners. Set the absolute path to
your PhaseTracer installation, including the trailing slash, in
`config/config_user.json`, for example

```json
{"PhaseTracer_directory": "/path/to/PhaseTracer/"}
```

Run from the repository root:

```bash
python -m examples.command_line_interface_PythonPotential \
  rss 1 output/RSS/RSS_BP3_CT input/RSS/RSS_BP3.txt --vw 1
```

This script uses the legacy model labels (`rss`, `rss_ht`, `toy`, `smpluscubic`,
`bminusl`). For example, `rss` corresponds to the benchmark C++ model `RSS_BP`.
The GW modes, `--vw` and `--gw-sources` are the same as in the C++-potential example.

# Credit and citations

The authors of `TransitionSolver` are Andrew Fowlie, Peter Athron, Csaba Balazs, Lachlan Morris, with the bulk of the original code having been developed by Lachlan Morris during his PhD. If you use `TransitionSolver`, please cite

```bibtex
@article{Athron:2022mmm,
    author = "Athron, Peter and Bal{\'a}zs, Csaba and Morris, Lachlan",
    title = "{Supercool subtleties of cosmological phase transitions}",
    eprint = "2212.07559",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    doi = "10.1088/1475-7516/2023/03/006",
    journal = "JCAP",
    volume = "03",
    pages = "006",
    year = "2023"
}

@article{Athron:2024xrh,
    author = "Athron, Peter and Balazs, Csaba and Fowlie, Andrew and Morris, Lachlan and Searle, William and Xiao, Yang and Zhang, Yang",
    title = "{PhaseTracer2: from the effective potential to gravitational waves}",
    eprint = "2412.04881",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    doi = "10.1140/epjc/s10052-025-14258-y",
    journal = "Eur. Phys. J. C",
    volume = "85",
    number = "5",
    pages = "559",
    year = "2025"
}

@article{Athron:2020sbe,
    author = "Athron, Peter and Bal\'azs, Csaba and Fowlie, Andrew and Zhang, Yang",
    title = "{PhaseTracer: tracing cosmological phases and calculating transition properties}",
    eprint = "2003.02859",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    reportNumber = "CoEPP-MN-20-3",
    doi = "10.1140/epjc/s10052-020-8035-2",
    journal = "Eur. Phys. J. C",
    volume = "80",
    number = "6",
    pages = "567",
    year = "2020"
}
```
