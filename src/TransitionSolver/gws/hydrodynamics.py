"""
Hydrodynamic quantities for phase transitions and gravitational waves
=====================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
import warnings

import numpy as np
from numpy import pi
import scipy.optimize

from ..analysis.phase_structure import Phase
from .numdiff import derivatives


GRAV_CONST = 6.7088e-39


class InvalidThermodynamicsError(ValueError):
    """The calculated thermodynamics cannot support the requested hydrodynamics."""


def hubble_squared_from_energy_density(energy_density):
    return 8 * pi * GRAV_CONST / 3 * energy_density


@dataclass
class HydroVars:
    """
    Represent hydrodynamic variables in true and false vacuum
    """
    pressureFalse: float
    energyDensityFalse: float
    enthalpyDensityFalse: float
    entropyDensityFalse: float
    soundSpeedSqFalse: float

    pressureTrue: float
    energyDensityTrue: float
    enthalpyDensityTrue: float
    entropyDensityTrue: float
    soundSpeedSqTrue: float

    T: float
    cosmological_energy_density_false: float
    assumes_radiation_domination: bool

    def validate_sound_speeds(self, context="Hydrodynamic calculation"):
        """Require finite, positive sound-speed squared in both phases."""
        for phase, value in (
            ("false", self.soundSpeedSqFalse),
            ("true", self.soundSpeedSqTrue),
        ):
            if not np.isfinite(value) or value <= 0:
                raise InvalidThermodynamicsError(
                    f"{context}: {phase}-phase c_s^2={value:.6g} at T={self.T:.6g}. "
                    "Sound-speed squared must be finite and positive. Check the "
                    "potential's thermal treatment and numerical derivatives."
                )

    @property
    def traceAnomalyFalse(self):
        return (self.energyDensityFalse - 3 * self.pressureFalse) / 4

    @property
    def traceAnomalyTrue(self):
        return (self.energyDensityTrue - 3 * self.pressureTrue) / 4

    @property
    def pseudotraceFalse(self):
        return (self.energyDensityFalse -
                self.pressureFalse / self.soundSpeedSqTrue) / 4

    @property
    def pseudotraceTrue(self):
        # note following #arXiv:2004.06995 we use the speed of sound
        # in the *true* vacuum here
        return (self.energyDensityTrue -
                self.pressureTrue / self.soundSpeedSqTrue) / 4

    @property
    def alpha(self):
        return 4 / 3 * (self.pseudotraceFalse -
                        self.pseudotraceTrue) / self.enthalpyDensityFalse

    @property
    def soundSpeedTrue(self):
        return self.soundSpeedSqTrue**0.5

    @property
    def soundSpeedFalse(self):
        return self.soundSpeedSqFalse**0.5

    @property
    def cj_velocity(self):
        """
        @returns Chapman-Jouguet velocity
        """
        self.validate_sound_speeds("CJ wall-velocity calculation")
        return (1. + (3. * self.alpha * (1. - self.soundSpeedSqTrue + 3. * self.soundSpeedSqTrue *
                self.alpha))**0.5) / (1. / self.soundSpeedTrue + 3. * self.soundSpeedTrue * self.alpha)

    @property
    def available_energy_fraction(self):
        """
        @returns fraction of energy available for sourcing GWs before
        accounting for the efficiency coefficients to specific sources
        (ie taking kappa = 1)
        """
        return (self.pseudotraceFalse - self.pseudotraceTrue) / \
            self.cosmological_energy_density_false

    @property
    def hubble_constant(self):
        return hubble_squared_from_energy_density(
            self.cosmological_energy_density_false
        )**0.5

    def average_pressure_density(self, pf):
        """
        """
        pt = 1 - pf
        return self.pressureFalse * pf + self.pressureTrue * pt

    def adiabatic_index(self, pf):
        """
        Use energy conservation for the average energy and average the phase
        pressures when the ground-state normalisation is known. When assuming
        radiation-domination, as currently required when the phases cannot
        extend to T=0, use Gamma = 4/3.
        """
        if self.assumes_radiation_domination:
            return 4 / 3
        return 1. + self.average_pressure_density(pf) / self.energyDensityFalse


def interpolate_hydro_vars(
        hv1: HydroVars, hv2: HydroVars, T: float) -> HydroVars:
    """
    @returns Hydrodynamic variables from linear interpolation between two temperatures
    """
    def linear_interpolate(val1: float, val2: float) -> float:
        f = (T - hv1.T) / (hv2.T - hv1.T)
        return val1 + f * (val2 - val1)

    data = []
    for field in fields(HydroVars):
        value1 = getattr(hv1, field.name)
        value2 = getattr(hv2, field.name)

        if isinstance(value1, bool):
            if value1 != value2:
                raise ValueError(
                    "Cannot interpolate between different cosmological assumptions"
                )
            data.append(value1)
        else:
            data.append(linear_interpolate(value1, value2))

    return HydroVars(*data)


def guess_delta_t(from_phase: Phase, to_phase: Phase, potential, T: float) -> float:
    """
    @returns Delta T that wouldn't take us below Tmin or above Tmax

    N.B. we make 2 steps f(x +/- 2 * dx) to compute second derivatives hence
    factors of 0.5 below.

    We don't care about Tc because we can sample in the region
    Tc < T < Tmax for the purpose of differentiation
    """
    Tmin = max(from_phase.T[0], to_phase.T[0])
    Tmax = min(from_phase.T[-1], to_phase.T[-1])
    delta_t = max(0.0005 * Tmax, 0.0001 * potential.get_temperature_scale())
    return min(delta_t, 0.5 * (T - Tmin), 0.5 * (Tmax - T))


def _make_hydro_vars(phase, potential, T, delta_t, ground_state_energy=0.):

    def free_energy(x: float) -> float:
        # A finite-difference sample can round just outside the phase range.
        if x != T and (x < phase.T[0] or x > phase.T[-1]):
            endpoint = phase.T[0] if x < phase.T[0] else phase.T[-1]
            if abs(x - endpoint) <= 10 * max(math.ulp(T), math.ulp(endpoint)):
                x = endpoint
        phi = phase.find_phase_at_t(x, potential)
        return potential.free_energy_density(phi, x) - ground_state_energy

    # At a phase endpoint, the central difference step can be zero.
    # Use a one-sided stencil within the traced temperature range.
    one_sided = T + delta_t == T or T - delta_t == T
    if one_sided:
        below = T - phase.T[0]
        above = phase.T[-1] - T
        delta_t = max(
            0.0005 * phase.T[-1], 0.0001 * potential.get_temperature_scale()
        )
        if below >= above:
            delta_t = -min(delta_t, below / 5)
        else:
            delta_t = min(delta_t, above / 5)
        if T + delta_t == T:
            raise ValueError(f"No temperature interval for derivatives at T={T}")

    f, df, d2f = derivatives(free_energy, T, delta_t, one_sided=one_sided)

    # Pressure
    p = -f

    # Energy density
    e = f - T * df

    # Enthalpy density
    w = -T * df

    # Entropy density
    s = -df

    # Sound speed squared
    c2 = df / (T * d2f)

    return {"p": p, "e": e, "w": w, "s": s, "c2": c2}


def radiation_energy_density(potential, T: float) -> float:
    raddof = potential.raddof
    return pi**2 / 30 * raddof * T**4


def _cosmological_energy_density(
        hvf, hvt, potential, T: float, ground_state_energy) -> float:
    if ground_state_energy is not None:
        return hvf["e"]

    # When the potential is unavailable at T = 0, approximate
    # rho_true(T) - rho_ground(0) by the radiation energy density. Thus
    # rho_false(T) - rho_ground(0) = Delta rho(T) + rho_r(T).
    return radiation_energy_density(potential, T) \
        + hvf["e"] - hvt["e"]


def make_hydro_vars(from_phase: Phase, to_phase: Phase, potential, T: float,
                    ground_state_energy=0., *, check_sound_speeds=False) -> HydroVars:
    """
    @returns Hydrodynamical variables in true and false vacuum
    """
    delta_t = guess_delta_t(from_phase, to_phase, potential, T)

    normalisation = 0. if ground_state_energy is None else ground_state_energy
    hvt = _make_hydro_vars(to_phase, potential, T, delta_t, normalisation)
    hvf = _make_hydro_vars(from_phase, potential, T, delta_t, normalisation)

    cosmological_energy_density = _cosmological_energy_density(
        hvf, hvt, potential, T, ground_state_energy
    )

    hydro = HydroVars(
        *hvf.values(), *hvt.values(), T, cosmological_energy_density,
        ground_state_energy is None
    )
    if check_sound_speeds:
        hydro.validate_sound_speeds()
    return hydro


def cosmological_energy_density(
        from_phase: Phase, to_phase: Phase, potential, T: float,
        ground_state_energy=0.) -> float:
    """
    @returns The false-phase energy density used to calculate the Hubble rate.
    """
    delta_t = guess_delta_t(from_phase, to_phase, potential, T)
    normalisation = 0. if ground_state_energy is None else ground_state_energy
    hvf = _make_hydro_vars(
        from_phase, potential, T, delta_t, normalisation
    )

    if ground_state_energy is not None:
        return hvf["e"]

    hvt = _make_hydro_vars(to_phase, potential, T, delta_t, normalisation)
    return _cosmological_energy_density(
        hvf, hvt, potential, T, ground_state_energy
    )


def _energy_density(from_phase: Phase, to_phase: Phase,
                    potential, T: float, use_from_phase, ground_state_energy=0.) -> float:
    """
    To and from phase are required to deduce appropriate step in numerical derivative

    @returns Energy density in from or to phase
    """
    delta_t = guess_delta_t(from_phase, to_phase, potential, T)
    phase = from_phase if use_from_phase else to_phase
    return _make_hydro_vars(phase, potential, T, delta_t, ground_state_energy)["e"]


def energy_density_from_phase(*args, **kwargs) -> float:
    return _energy_density(*args, **kwargs, use_from_phase=True)


def energy_density_to_phase(*args, **kwargs) -> float:
    return _energy_density(*args, **kwargs, use_from_phase=False)


def reheat_temperature(
    from_phase: Phase,
    to_phase: Phase,
    potential,
    T: float,
    T_c: float,
    T_min: float,
) -> float | None:
    """
    Calculate the temperature after instantaneous reheating by solving
    rho_false(T) = rho_true(T_reh).
    """
    T_sep = min(0.001 * (T_c - T_min), 0.5 * (T - T_min))
    rho_false = energy_density_from_phase(from_phase, to_phase, potential, T)

    def objective(T_reh):
        rho_true = energy_density_to_phase(from_phase, to_phase, potential, T_reh)
        return rho_true - rho_false

    if objective(T_c) >= 0:
        max_T = T_c
    else:
        max_T = to_phase.T[-1] - 2.0 * T_sep
        if max_T > T_c and objective(max_T) < 0:
            warnings.warn("Cannot find reheat temperature")
            return None

    return scipy.optimize.toms748(objective, T, max_T)
