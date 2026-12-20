"""Run RSS BP3 with PhaseTracer action and print its transition temperatures.

Run from the repository root with ``python -m examples.barebones_example``.
"""

from TransitionSolver import (
    build_phase_tracer,
    find_phase_history,
    load_potential,
    read_phase_tracer,
    run_phase_tracer,
)


def main():
    model = "RSS_BP"
    model_header = f"{model}.hpp"
    point = [
        # RSS BP3 inputs: c1, b3, theta, singlet VEV, singlet mass.
        -1001.0117821782178,
        -657.0900975959134,
        0.2733964147899184,
        700.1886456656732,
        896.6586195284292,
    ]
    settings_file = "src/TransitionSolver/settings/PT_settings_RSS_BP.json"
    vw = 1.0

    print(f"Running TransitionSolver for {model} with parameters {point}", flush=True)
    potential = load_potential(model_header)(point)
    # Reuse the coefficients fitted by the potential constructor.
    fitted_point = list(potential.get_parameter_point())
    runner = build_phase_tracer(model_header)
    raw_structure = run_phase_tracer(
        runner, point=fitted_point, pt_settings_file=settings_file
    )
    structure = read_phase_tracer(raw_structure)
    history = find_phase_history(potential, structure, bubble_wall_velocity=vw)

    print(f"Valid cosmological history = {history['valid']}")
    for transition_id, transition in history["transitions"].items():
        if not transition.get("analysed"):
            continue
        print(f"Transition {transition_id}")
        for name in ("T_n", "T_p", "T_f"):
            temperature = transition.get(name)
            value = "not reached" if temperature is None else f"{temperature:.3f} GeV"
            print(f"  {name} = {value}")


if __name__ == "__main__":
    main()
