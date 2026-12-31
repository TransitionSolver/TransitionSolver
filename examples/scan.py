"""Scan the RSS BP3 singlet mass using PhaseTracer action.

The script prints each result and writes also writes them to ``rss_scan.csv``. The other four inputs are fixed to  BP3 values and the wall speed is set to 0.9999. """

import csv
from pathlib import Path

from TransitionSolver import (
    build_phase_tracer,
    find_phase_history,
    load_potential,
    read_phase_tracer,
    run_phase_tracer,
)
from TransitionSolver.gws import GWAnalyser, lisa


MASSES = range(1200, 799, -25)


def scan_point(mass, model, runner, settings_file):
    # c1, b3, theta, singlet VEV, singlet mass.
    point = [
        -1001.0117821782178,
        -657.0900975959134,
        0.2733964147899184,
        700.1886456656732,
        mass,
    ]
    potential = model(point)
    fitted_point = list(potential.get_parameter_point())
    structure = read_phase_tracer(
        run_phase_tracer(runner, point=fitted_point, pt_settings_file=settings_file)
    )
    if not structure.paths:
        return {"status": "no phase path"}

    history = find_phase_history(potential, structure, bubble_wall_velocity=0.9999)
    valid_ids = {
        transition_id
        for path in history["paths"]
        if path["valid"]
        for transition_id in path["transitions"]
    }
    # Follow the final transition toward the low-temperature phase, including
    # cases where the phase history stopped before reaching that phase.
    final_ids = [
        str(path[-1])
        for path in structure.paths
        if path and str(path[-1]) in history["transitions"]
    ]
    if not final_ids:
        return {"status": "no first-order transition on a phase path"}
    transition_id = next((tid for tid in final_ids if tid in valid_ids), final_ids[0])
    transition = history["transitions"][transition_id]

    if transition.get("T_p") is None:
        row = {
            "status": "no percolation",
            "detail": transition.get("error"),
            "no_percolation": True,
            "no_completion": True,
        }
        temperatures = transition.get("T", [])
        fractions = transition.get("Pf", [])
        if temperatures and len(temperatures) == len(fractions):
            row.update(T_last_GeV=temperatures[-1], Pf_last=fractions[-1])
        elif temperatures:
            # With no nucleation window, only action samples may be available.
            row["T_last_GeV"] = min(temperatures)
        return row

    completed = transition.get("T_f") is not None
    shrinking = transition.get("decreasing_v_phys_p") is True
    volume_derivative = transition["deriv_physical_volume"][transition["idx_p"]]
    row = {
        "T_p_GeV": transition["T_p"],
        "T_f_GeV": transition.get("T_f"),
        "R_sep_GeV_inv": transition.get("bubble_separation_p"),
        "alpha": transition.get("alpha_p"),
        "V_phys_f_growing_at_T_p": bool(volume_derivative > 0),
        "no_percolation": False,
        "no_completion": not completed,
        "status": "Phase Transition completes" if completed else "no completion",
    }
    if completed and shrinking and transition_id in valid_ids:
        try:
            gw = GWAnalyser(
                potential, {"transitions": {transition_id: transition}},
                phase_structure=structure, force_relevant=True,
            )
            row["LISA_SNR"] = lisa.SNR(gw.gw_total)
        except Exception as error:
            row.update(status="GW calculation failed", detail=" ".join(str(error).split()))
    return row


def print_result(mass, row):
    values = [f"m_s = {mass:g} GeV", row["status"]]
    for key, label, unit in (
        ("T_p_GeV", "T_p", " GeV"),
        ("T_f_GeV", "T_f", " GeV"),
        ("R_sep_GeV_inv", "R_sep", " GeV^-1"),
        ("alpha", "alpha", ""),
        ("LISA_SNR", "LISA SNR", ""),
        ("T_last_GeV", "T_last", " GeV"),
        ("Pf_last", "P_f", ""),
    ):
        if row.get(key) is not None:
            values.append(f"{label} = {row[key]:.9g}{unit}")
    if row.get("V_phys_f_growing_at_T_p"):
        values.append("physical false-vacuum volume is growing at T_p")
    if row.get("detail"):
        values.append(row["detail"])
    print(" | ".join(values), flush=True)


def main():
    header = "RSS_BP.hpp"
    settings_file = Path(__file__).resolve().parents[1] / (
        "src/TransitionSolver/settings/PT_settings_RSS_BP.json"
    )
    runner = build_phase_tracer(header)
    model = load_potential(header)
    results_file = Path("rss_scan.csv")
    with results_file.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=(
                "m_s_GeV", "T_p_GeV", "T_f_GeV", "R_sep_GeV_inv", "alpha", "LISA_SNR",
                "no_completion", "no_percolation", "V_phys_f_growing_at_T_p",
                "T_last_GeV", "Pf_last", "status", "detail",
            ),
        )
        writer.writeheader()
        for mass in MASSES:
            try:
                row = scan_point(mass, model, runner, settings_file)
            except Exception as error:
                row = {"status": "calculation failed", "detail": " ".join(str(error).split())}
            print_result(mass, row)
            writer.writerow({"m_s_GeV": mass, **row})
            output.flush()
    print(f"Saved scan results to {results_file}")


if __name__ == "__main__":
    main()
