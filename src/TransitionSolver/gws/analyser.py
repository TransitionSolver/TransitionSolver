"""
Analyse gravitational wave signals
==================================
"""

from __future__ import annotations

import json
import logging
import warnings
from functools import cached_property, lru_cache
from importlib.resources import files

import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, optimize

from ..analysis.phase_structure import PhaseStructure
from ..models.analysable_potential import AnalysablePotential
from .giese_kappa import kappaNuMuModel
from . import hydrodynamics
from ..phasetracer import read_phase_tracer


KELVIN_TO_GEV = 8.617e-14
GEV_TO_HZ = 1.519e24
T0 = 2.725 * KELVIN_TO_GEV
N_EFF = 3.046
G0 = 2 + 7 / 11 * N_EFF
S0 = 2 * np.pi**2 / 45 * G0 * T0**3
KM_TO_MPC = 3.241e-20
H_OVER_H0 = 1.0 / (100 * KM_TO_MPC / GEV_TO_HZ)
ZP = 10  # Sound wave peak frequency from simulations

TEMPERATURE_UNCERTAINTY_START_PF = 0.9

logger = logging.getLogger(__name__)

GW_TEMPLATE_CHOICES_FILE = "gw_template_choices.json"


def read_gw_template_choices() -> dict:
    template_file = files("TransitionSolver.settings").joinpath(
        GW_TEMPLATE_CHOICES_FILE
    )

    with template_file.open("r", encoding="utf-8") as f:
        return json.load(f)


def interpolate_transition_report(
    transition_report: dict, key: str, temperature: float
) -> float:
    """Linearly interpolate a transition-history quantity in temperature."""
    temperatures = np.asarray(transition_report["T"], dtype=float)
    values = np.asarray(transition_report[key], dtype=float)
    if not temperatures.min() <= temperature <= temperatures.max():
        raise ValueError(
            f"Cannot interpolate {key} at T={temperature}: the saved "
            f"temperature range is [{temperatures.min()}, {temperatures.max()}]"
        )
    order = np.argsort(temperatures)
    return float(np.interp(temperature, temperatures[order], values[order]))


# TODO: consider making T_s solving Pf(T_s) = 0.9 a milestone temp in
#       transition analysis.  Then the function below is not needed
def _temperature_at_false_vacuum_fraction(
    transition_report: dict, target_pf: float
) -> float:
    """Interpolate the temperature at the first downward crossing of target Pf."""
    temperatures = np.asarray(transition_report["T"], dtype=float)
    false_vacuum_fractions = np.asarray(transition_report["Pf"], dtype=float)
    if temperatures.shape != false_vacuum_fractions.shape:
        raise ValueError("Saved T and Pf histories have different lengths")
    if len(temperatures) == 0:
        raise ValueError("Saved T and Pf histories are empty")
    if false_vacuum_fractions[0] == target_pf:
        return float(temperatures[0])

    for i in range(1, len(false_vacuum_fractions)):
        previous_pf = false_vacuum_fractions[i - 1]
        current_pf = false_vacuum_fractions[i]
        if previous_pf >= target_pf >= current_pf:
            if previous_pf == current_pf:
                return float(temperatures[i - 1])
            return float(
                np.interp(
                    target_pf,
                    [current_pf, previous_pf],
                    [temperatures[i], temperatures[i - 1]],
                )
            )

    raise ValueError(
        f"Cannot determine the temperature at Pf={target_pf}: the saved "
        "history does not contain a downward crossing of this value"
    )


class AnalyseIndividualTransition:
    """
    Analyze gravitational wave signals from a single transition
    """

    def __init__(
        self,
        phase_structure: PhaseStructure,
        transition_report: dict,
        potential: AnalysablePotential,
        use_bubble_sep=True,
        *,
        sound_wave_template,
        turbulence_template,
        collision_template,
        kappa_coll,
        kappa_turb,
        source_temperature=None,
    ):
        self.sound_wave_template = sound_wave_template
        self.turbulence_template = turbulence_template
        self.collision_template = collision_template
        self.kappa_turb = kappa_turb
        self.kappa_coll = kappa_coll
        self.use_bubble_sep = use_bubble_sep
        self.source_temperature = source_temperature

        self.transition_report = transition_report
        self.from_phase = phase_structure.phases[transition_report["false_phase"]]
        self.to_phase = phase_structure.phases[transition_report["true_phase"]]
        self.potential = potential
        self._ground_state_energy_density = phase_structure.ground_state_energy_density

        if not self.at_percolation:
            sampled_min = min(transition_report["T"])
            sampled_max = max(transition_report["T"])
            if not sampled_min <= self.source_temperature <= sampled_max:
                raise ValueError(
                    "Source temperature must be within the saved transition-history "
                    f"range [{sampled_min}, {sampled_max}]"
                )

        self.hydro_transition_temp = hydrodynamics.make_hydro_vars(
            self.from_phase,
            self.to_phase,
            self.potential,
            self.transition_temp,
            self._ground_state_energy_density,
            check_sound_speeds=True,
        )

        self.hydro_redshift_temp = hydrodynamics.make_hydro_vars(
            self.from_phase,
            self.to_phase,
            self.potential,
            self.redshift_temp,
            self._ground_state_energy_density,
            check_sound_speeds=True,
        )

    @cached_property
    def hydro_Tf(self):
        """Calculate completion hydrodynamics on first access."""
        return hydrodynamics.make_hydro_vars(
            self.from_phase,
            self.to_phase,
            self.potential,
            self.completion_temp_Tf,
            self._ground_state_energy_density,
            check_sound_speeds=True,
        )

    @property
    def at_percolation(self):
        return self.source_temperature is None

    @property
    def transition_temp(self) -> float:
        if not self.at_percolation:
            return self.source_temperature
        return self.transition_report["T_p"]

    @property
    def completion_temp_Tf(self) -> float:
        return self.transition_report["T_f"]

    @cached_property
    def redshift_temp(self) -> float:
        if not self.at_percolation:
            T_min = max(
                self.from_phase.T[0],
                self.to_phase.T[0],
                self.potential.minimum_temperature,
            )
            return hydrodynamics.reheat_temperature(
                self.from_phase,
                self.to_phase,
                self.potential,
                self.source_temperature,
                self.transition_report["T_c"],
                T_min,
            )
        return self.transition_report["Treh_p"]

    @property
    def bubble_wall_velocity(self) -> float:
        if not self.at_percolation:
            return interpolate_transition_report(
                self.transition_report,
                "bubble_wall_velocity",
                self.source_temperature,
            )
        return self.transition_report["bubble_wall_velocity_p"]

    @property
    def redshift_freq(self):
        """
        a1/a0 = (s0/s1)^(1/3) and convert from GeV to Hz
        """
        return (S0 / self.hydro_redshift_temp.entropyDensityTrue) ** (1 / 3) * GEV_TO_HZ

    @property
    def redshift_amp(self):
        """
        (a1/a0)^4 (H0/H1)^2 = (s0/s1)^(4/3) * (H0/H1)^2, and absorb h^2 factor
        """
        return (
            (S0 / self.hydro_redshift_temp.entropyDensityTrue) ** (4 / 3)
            * self.hydro_transition_temp.hubble_constant**2
            * H_OVER_H0**2
        )

    @property
    def Pf(self):
        if not self.at_percolation:
            return interpolate_transition_report(
                self.transition_report, "Pf", self.source_temperature
            )
        return self.transition_report["perc_threshold_pf"]

    @cached_property
    def kappa_sw(self) -> float:
        """Return the sound-wave efficiency from the two-sound-speed model."""
        hydro = self.hydro_transition_temp
        use_cj = self.transition_report["use_cj_velocity"]
        if use_cj:
            # Evaluate the CJ speed at the same temperature as alpha and the sound speeds.
            bubble_wall_velocity = hydro.cj_velocity
        else:
            wall_velocity = self.bubble_wall_velocity
            bubble_wall_velocity = min(max(wall_velocity, 1e-6), 0.999999)
            if bubble_wall_velocity != wall_velocity:
                logger.warning(
                    "bubble wall velocity adjusted from %s to %s to avoid numerical instability",
                    wall_velocity,
                    bubble_wall_velocity,
                )

        kappa_sw = kappaNuMuModel(
            hydro.soundSpeedSqTrue,
            hydro.soundSpeedSqFalse,
            hydro.alpha,
            bubble_wall_velocity,
            use_cj=use_cj,
        )

        if kappa_sw > 1:
            raise RuntimeError(f"kappa_sw > 1: {kappa_sw}")

        if kappa_sw <= 0:
            raise RuntimeError(f"kappa_sw <= 0: {kappa_sw}")

        return kappa_sw

    @property
    def kinetic_energy_fraction(self) -> float:
        """
        @returns Kinetic energy fraction
        """
        K = self.kappa_sw * self.hydro_transition_temp.available_energy_fraction

        if K > 1:
            logger.warning("K > 1: %s", K)

        if K < 0:
            raise RuntimeError("K < 0: {K}")

        return K

    @property
    def scalar_field_energy_fraction(self) -> float:
        """
        @returns energy fraction in the scalar-field / bubble walls which
        sources GWs from bubble collisions
        """
        if self.collision_template is None:
            return 0.0

        if self.kappa_coll is None:
            raise ValueError(
                "`kappa_coll` must be set when `collision_template` is not None."
            )

        K = self.kappa_coll * self.hydro_transition_temp.available_energy_fraction

        if K > 1:
            logger.warning("K > 1: %s", K)

        if K < 0:
            raise RuntimeError("K < 0: {K}")

        return K

    @property
    def length_scale(self) -> float:
        """
        @returns Characteristic bubble length scale
        """
        if not self.at_percolation:
            key = "bubble_separation" if self.use_bubble_sep else "bubble_radius"
            return interpolate_transition_report(
                self.transition_report, key, self.source_temperature
            )

        key = "bubble_separation_p" if self.use_bubble_sep else "bubble_radius_p"
        return self.transition_report[key]

    @property
    def length_scale_Tf(self) -> float:
        """
        @returns Characteristic bubble length scale
        """
        key = "bubble_separation_f" if self.use_bubble_sep else "bubble_radius_f"
        return self.transition_report[key]

    @property
    def upsilon(self):
        # Assume the rotational modes are negligible
        fluid_velocity = (
            self.kinetic_energy_fraction
            / self.hydro_transition_temp.adiabatic_index(self.Pf)
        ) ** 0.5
        tau_sw = self.length_scale / fluid_velocity
        return (
            1.0
            - (1 + 2.0 * self.hydro_transition_temp.hubble_constant * tau_sw) ** -0.5
        )

    ####################################################################################
    # Sound waves: single broken power law fit from lattice simulations.               #
    # Paper: https://arxiv.org/abs/1704.05871                                          #
    # Select in gw_template_choices.json with:                                         #
    #     "sound_wave_template": "sgbp_lattice_2017"                                   #
    ####################################################################################

    @property
    def peak_frequency_sw_sgbp_lattice_2017(self):
        """
        From https://arxiv.org/pdf/1704.05871
        """
        return self.redshift_freq / self.length_scale * ZP / (2 * np.pi)

    @property
    def peak_amplitude_sw_sgbp_lattice_2017(self) -> float:
        """
        Fit from https://arxiv.org/abs/1704.05871 taking account of erratum
        """
        A = 2.061
        OMEGA_SW = 0.012
        return (
            A
            * OMEGA_SW
            * self.redshift_amp
            * self.kinetic_energy_fraction**2
            * self.hydro_transition_temp.hubble_constant
            * self.length_scale
            / self.hydro_transition_temp.soundSpeedFalse
            * self.upsilon
        )

    def spectral_shape_sw_sgbp_lattice_2017(self, f: float) -> float:
        x = f / self.peak_frequency_sw_sgbp_lattice_2017
        return x**3 * (7 / (4 + 3 * x**2)) ** 3.5

    def gw_sw_sgbp_lattice_2017(self, f):
        return (
            self.peak_amplitude_sw_sgbp_lattice_2017
            * self.spectral_shape_sw_sgbp_lattice_2017(f)
        )

    ####################################################################################
    # Sound waves: double broken power law based on the sound-shell model.             #
    # Papers: https://arxiv.org/abs/1909.10040,                                        #
    # https://arxiv.org/abs/2209.13551 and https://arxiv.org/abs/2308.12943            #
    # Select in gw_template_choices.json with:                                         #
    #     "sound_wave_template": "dbpl_sound_shell"                                    #
    ####################################################################################

    @property
    def rb_sw_dbpl_sound_shell(self):
        """
        @returns Ratio of shell thickness and bubble separation
        """
        v_w = self.bubble_wall_velocity
        c_s = self.hydro_transition_temp.soundSpeedFalse
        rb = abs(v_w - c_s) / v_w
        if not 0 <= rb <= 1:
            raise ValueError(
                "r_b is out of range for the Sound Shell Model template (expected 0 <= r_b <= 1): "
                f"r_b={rb}, v_w={v_w}, c_s={c_s}."
            )
        return rb

    @property
    def peak_frequency_sw_dbpl_sound_shell(self):
        """
        From https://arxiv.org/pdf/1909.10040 table 3 (largest alpha and vw,
        simultaneous nucleation condition)
        """
        return self.redshift_freq / self.length_scale * 7.7 / (2 * np.pi)

    @property
    def bubble_separation_break_frequency_sw_dbpl_sound_shell(self):
        """
        Lower break associated with the mean bubble separation. From
        https://arxiv.org/pdf/1909.10040 Eq. 6.1: z_b / z_p is approximately
        the relative sound-shell thickness, r_b.
        """
        return (
            self.rb_sw_dbpl_sound_shell
            * self.peak_frequency_sw_dbpl_sound_shell
        )

    def spectral_shape_sw_dbpl_sound_shell(self, f: float, k3=True):
        """
        From https://arxiv.org/abs/2209.13551 Eq. 2.11. Originally from https://arxiv.org/abs/1909.10040 Eq. 5.7
        """
        b = 1
        x = f / self.peak_frequency_sw_dbpl_sound_shell

        # IR power = 3. Modified according to https://arxiv.org/pdf/2308.12943
        if k3:
            m = (3 * self.rb_sw_dbpl_sound_shell**4 + b) / (
                self.rb_sw_dbpl_sound_shell**4 + 1
            )
            return (
                x**3
                * (
                    (1 + self.rb_sw_dbpl_sound_shell**4)
                    / (self.rb_sw_dbpl_sound_shell**4 + x**4)
                ) ** ((3 - b) / 4)
                * ((b + 4) / (b + 4 - m + m * x**2)) ** ((b + 4) / 2)
            )

        # IR power = 9
        m = (9 * self.rb_sw_dbpl_sound_shell**4 + b) / (
            self.rb_sw_dbpl_sound_shell**4 + 1
        )
        return (
            x**9
            * (
                (1 + self.rb_sw_dbpl_sound_shell**4)
                / (self.rb_sw_dbpl_sound_shell**4 + x**4)
            ) ** ((9 - b) / 4)
            * ((b + 4) / (b + 4 - m + m * x**2)) ** ((b + 4) / 2)
        )

    def mu_f_sw_dbpl_sound_shell(self, k3=True):
        x = np.logspace(-8, 8, 6000)
        f = x * self.peak_frequency_sw_dbpl_sound_shell
        shape = self.spectral_shape_sw_dbpl_sound_shell(f, k3=k3)
        return integrate.trapezoid(shape, x=np.log(x))

    def peak_amplitude_sw_dbpl_sound_shell(self, k3=True) -> float:
        """
        Based on https://arxiv.org/abs/1909.10040
        """
        mu_f = self.mu_f_sw_dbpl_sound_shell(k3=k3)
        normalization = 3.0 / mu_f / 2.061
        omega_ratio = 0.014 / 0.012
        return normalization * self.peak_amplitude_sw_sgbp_lattice_2017 * omega_ratio

    def gw_sw_dbpl_sound_shell(self, f):
        return (
            self.peak_amplitude_sw_dbpl_sound_shell()
            * self.spectral_shape_sw_dbpl_sound_shell(f)
        )

    ####################################################################################
    # Shared helpers for the 2022 semi-analytic sound-wave and collision templates.    #
    # Paper: https://arxiv.org/abs/2208.11697                                          #
    ####################################################################################

    def _peak_frequency_general_semi_analytic_2022(self, A):
        """
        From https://arxiv.org/pdf/2208.11697
        """
        return self.redshift_freq * (
            A
            * (8 * np.pi) ** (1 / 3)
            * self.bubble_wall_velocity
            / (2 * np.pi * self.length_scale)
        )

    def _spectral_shape_general_semi_analytic_2022(self, f, x, a, b, c):
        return (a + b) ** c / (b * x ** (-a / c) + a * x ** (b / c)) ** c

    ####################################################################################
    # Sound waves: semi-analytic fit.                                                  #
    # Paper: https://arxiv.org/abs/2208.11697                                          #
    # Select in gw_template_choices.json with:                                         #
    #     "sound_wave_template": "semi-analytic_2022"                                  #
    ####################################################################################

    @property
    def peak_frequency_sw_semi_analytic_2022(self):
        """
        From https://arxiv.org/pdf/2208.11697 table I 6th column
        """
        A = 0.66
        return self._peak_frequency_general_semi_analytic_2022(A)

    @property
    def peak_amplitude_sw_semi_analytic_2022(self) -> float:
        """
        Based on https://arxiv.org/abs/2208.11697 table I 6th column
        """
        K = self.kappa_sw * self.hydro_transition_temp.available_energy_fraction
        A = 5.14e-2
        return (
            A
            * self.redshift_amp
            * (
                self.hydro_transition_temp.hubble_constant
                * self.length_scale
                / ((8 * np.pi) ** (1 / 3) * self.bubble_wall_velocity)
            )
            ** 2
            * K**2
        )

    def spectral_shape_sw_semi_analytic_2022(self, f):
        """
        Based on https://arxiv.org/abs/2208.11697 table I 6th column
        """
        a = 2.36
        b = 2.36
        c = 3.69
        x = f / self.peak_frequency_sw_semi_analytic_2022
        return self._spectral_shape_general_semi_analytic_2022(f, x, a, b, c)

    def gw_sw_semi_analytic_2022(self, f):
        return (
            self.peak_amplitude_sw_semi_analytic_2022
            * self.spectral_shape_sw_semi_analytic_2022(f)
        )
    
    ####################################################################################
    # Sound waves: double broken power law fit to Higgsless fluid simulations.         #
    # Paper: https://arxiv.org/abs/2409.03651                                          #
    # Select in gw_template_choices.json with:                                         #
    #     "sound_wave_template": "higgsless_2024"                                      #
    ####################################################################################

    @property
    def peak_amplitude_sw_higgsless_2024(self) -> float:
        """
        Fit from https://arxiv.org/abs/2409.03651 Eq.5.8
        Parameters from https://arxiv.org/abs/2409.03651
        OMEGA_SW: eq.4.12
        S: eq.5.4
        Cosmic expansion correction factor to the flat space-time simulation results
        is calculated using the paper's proxy for the integrated kinetic energy source
        rather than using the class's general upsilon factor.
        """
        OMEGA_SW = 3.11e-2
        S = 0.84
        b = 1.17
        
        k2 = S * self.kinetic_energy_fraction
        RH = self.hydro_transition_temp.hubble_constant * self.length_scale

        report = self.transition_report

        if report.get("T_f") is not None:
            hubble_f = self.hydro_Tf.hubble_constant
            length_f = self.length_scale_Tf
        else:
            key = "bubble_separation" if self.use_bubble_sep else "bubble_radius"
            hubble_f = report["H"][-1]
            length_f = report[key][-1]

            if not (0 < hubble_f < np.inf and 0 < length_f < np.inf):
                raise ValueError(
                    "Higgsless template: invalid final Hubble rate or bubble length."
                )

            warnings.warn(
                f"Higgsless template: no T_f for transition {report['false_phase']} -> "
                f"{report['true_phase']}; using the final calculated "
                f"Hubble rate and bubble length (final P_f={report['Pf'][-1]:.4g}, "
                f"completion threshold={report['completion_threshold']:.4g}).",
                RuntimeWarning,
            )

        factor = (8 * np.pi)**(1/3)
        betaTf = factor * self.bubble_wall_velocity / length_f
        
        betaoverH_Tf = betaTf / hubble_f
        dt0 = 11 / betaoverH_Tf
        fluid_velocity = (self.kinetic_energy_fraction /
                          self.hydro_transition_temp.adiabatic_index(self.Pf))**0.5
        tau_sw = self.length_scale / fluid_velocity 
        # Eq. (2.34) uses Hubble-normalized conformal time.
        # At the transition epoch, the physical shock time is its conformal-time proxy.
        dtfin = tau_sw * self.hydro_transition_temp.hubble_constant

        # Integrate Eq. (2.34) directly, rescaling elapsed conformal time x. 
        if dt0 < 1:
            # u = x / (dt0 + x) resolves the narrow decay at small dt0.
            time_integral = dt0 * integrate.quad(
                lambda u: (1 - u)**(2 * b) / ((1 - u) + dt0 * u)**2,
                0, dtfin / (dt0 + dtfin), epsabs=0, epsrel=1e-8,
            )[0]
        else:
            # u = x / (1 + x) resolves the expansion factor, including dt0 = 1.
            time_integral = integrate.quad(
                lambda u: (dt0 * (1 - u) / (dt0 * (1 - u) + u))**(2 * b),
                0, dtfin / (1 + dtfin), epsabs=0, epsrel=1e-8,
            )[0]
        k2int = k2**2 * time_integral
        
        integrated_amplitude = 3 * OMEGA_SW * self.redshift_amp * k2int * RH

        shape_k1 = 0.39
        shape_k2 = 0.45
        shape_n3 = -3.0
        x_peak = self._peak_frequency_ratio_sw_higgsless_2024(
            shape_k1, shape_k2, shape_n3
        )
        shape_at_peak = self._spectral_shape_raw_sw_higgsless_2024(
            x_peak, shape_k1, shape_k2, shape_n3
        )
        shape_integral = self._spectral_shape_integral_sw_higgsless_2024(
            shape_k1, shape_k2, shape_n3
        )
        
        return integrated_amplitude * shape_at_peak / shape_integral
    
    @property
    def peak_frequency_sw_higgsless_2024(self) -> float:
        """
        Numerically determined maximum of the double broken power-law shape.
        """
        k1 = 0.39
        k2 = 0.45
        n3 = -3.0
        x_peak = self._peak_frequency_ratio_sw_higgsless_2024(k1, k2, n3)
        return x_peak * self.redshift_freq / self.length_scale

    @staticmethod
    def _spectral_shape_raw_sw_higgsless_2024(x, k1, k2, n3):
        n1 = 3.0
        n2 = 1.0
        a1 = 3.6
        a2 = 2.4
        return (
            (x / k1) ** n1
            * (1 + (x / k1) ** a1) ** ((n2 - n1) / a1)
            * (1 + (x / k2) ** a2) ** ((n3 - n2) / a2)
        )

    @staticmethod
    @lru_cache(maxsize=None)
    def _peak_frequency_ratio_sw_higgsless_2024(k1, k2, n3):
        n1 = 3.0
        n2 = 1.0
        a1 = 3.6
        a2 = 2.4

        def log_derivative(log_x):
            x = np.exp(log_x)
            y1 = (x / k1) ** a1
            y2 = (x / k2) ** a2
            return (
                n1
                + (n2 - n1) * y1 / (1 + y1)
                + (n3 - n2) * y2 / (1 + y2)
            )

        return np.exp(optimize.brentq(log_derivative, -50.0, 50.0))

    @classmethod
    @lru_cache(maxsize=None)
    def _spectral_shape_integral_sw_higgsless_2024(cls, k1, k2, n3):
        def integrand(log_x):
            return cls._spectral_shape_raw_sw_higgsless_2024(
                np.exp(log_x), k1, k2, n3
            )

        return integrate.quad(integrand, -50.0, 50.0)[0]
    
    def spectral_shape_sw_higgsless_2024(self, f: float, k1, k2, n3) -> float:
        """
        From https://arxiv.org/abs/2409.03651
        """
        x = f * self.length_scale / self.redshift_freq
        x_peak = self._peak_frequency_ratio_sw_higgsless_2024(k1, k2, n3)
        shape = self._spectral_shape_raw_sw_higgsless_2024(x, k1, k2, n3)
        shape_at_peak = self._spectral_shape_raw_sw_higgsless_2024(
            x_peak, k1, k2, n3
        )
        return shape / shape_at_peak
        
    def gw_sw_higgsless_2024(self, f):
        """
        From https://arxiv.org/abs/2409.03651
        k1: eq.4.19
        k2: eq.4.18
        From https://arxiv.org/pdf/2403.03723
        n3: table I second row
        """
        k1 = 0.39
        k2 = 0.45
        n3 = -3.0
        return self.peak_amplitude_sw_higgsless_2024 * self.spectral_shape_sw_higgsless_2024(f, k1, k2, n3)

    ####################################################################################
    # Turbulence: analytic broken-power-law template.                                  #
    # Paper: https://arxiv.org/abs/0909.0622                                           #
    # Select in gw_template_choices.json with:                                         #
    #     "turbulence_template": "analytic_2009"                                       #
    ####################################################################################

    @property
    def peak_frequency_turb_analytic_2009(self):
        return 3.5 * self.redshift_freq / self.length_scale

    @property
    def peak_amplitude_turb_analytic_2009(self) -> float:
        A = 9.0
        return (
            A
            * self.redshift_amp
            * self.hydro_transition_temp.hubble_constant
            * self.length_scale
            * (self.kappa_turb * self.kinetic_energy_fraction) ** (3 / 2)
            * self._unnormalised_spectral_shape_turb_analytic_2009(
                self.peak_frequency_turb_analytic_2009
            )
        )

    def _unnormalised_spectral_shape_turb_analytic_2009(self, f: float) -> float:
        x = f / self.peak_frequency_turb_analytic_2009
        return x**3 / (
            (1 + x) ** (11 / 3)
            * (
                1
                + 8
                * np.pi
                * f
                / (self.redshift_freq * self.hydro_transition_temp.hubble_constant)
            )
        )

    def spectral_shape_turb_analytic_2009(self, f: float) -> float:
        return self._unnormalised_spectral_shape_turb_analytic_2009(
            f
        ) / self._unnormalised_spectral_shape_turb_analytic_2009(
            self.peak_frequency_turb_analytic_2009
        )

    def gw_turb_analytic_2009(self, f):
        return (
            self.peak_amplitude_turb_analytic_2009
            * self.spectral_shape_turb_analytic_2009(f)
        )

    ####################################################################################
    # Bubble collisions: semi-analytic fit.                                            #
    # Paper: https://arxiv.org/abs/2208.11697                                          #
    # Select in gw_template_choices.json with:                                         #
    #     "collision_template": "semi-analytic_2022"                                   #
    ####################################################################################

    @property
    def peak_frequency_coll_semi_analytic_2022(self):
        if self.peak_amplitude_coll_semi_analytic_2022 == 0:
            return 0.0
        """
        From https://arxiv.org/pdf/2208.11697 table I third column
        """
        A = 0.77
        return self._peak_frequency_general_semi_analytic_2022(A)

    @property
    def peak_amplitude_coll_semi_analytic_2022(self) -> float:
        """
        Based on https://arxiv.org/abs/2208.11697 table I third column
        """
        if self.collision_template is None:
            return 0.0

        if self.kappa_coll is None:
            raise ValueError(
                "`kappa_coll` must be set when `collision_template` is not None."
            )

        A = 5.13e-2
        return (
            A
            * self.redshift_amp
            * (
                self.hydro_transition_temp.hubble_constant
                * self.length_scale
                / ((8 * np.pi) ** (1 / 3) * self.bubble_wall_velocity)
            )
            ** 2
            * self.scalar_field_energy_fraction**2
        )

    def spectral_shape_coll_semi_analytic_2022(self, f):
        """
        Based on https://arxiv.org/abs/2208.11697 table I third column
        """
        a = 2.41
        b = 2.42
        c = 4.08
        x = f / self.peak_frequency_coll_semi_analytic_2022
        return self._spectral_shape_general_semi_analytic_2022(f, x, a, b, c)

    def gw_coll_semi_analytic_2022(self, f):
        return (
            self.peak_amplitude_coll_semi_analytic_2022
            * self.spectral_shape_coll_semi_analytic_2022(f)
        )

    ####################################################################################
    # Template dispatch                                                                #
    ####################################################################################

    def gw_sw(self, f):
        if self.sound_wave_template is None:
            return np.zeros_like(f, dtype=float)

        sound_wave_functions = {
            "sgbp_lattice_2017": self.gw_sw_sgbp_lattice_2017,
            "dbpl_sound_shell": self.gw_sw_dbpl_sound_shell,
            "semi-analytic_2022": self.gw_sw_semi_analytic_2022,
            "higgsless_2024": self.gw_sw_higgsless_2024
        }

        if self.sound_wave_template not in sound_wave_functions:
            raise ValueError(
                f"Unknown sound-wave template: {self.sound_wave_template}. "
                f"Allowed values are: {sorted(sound_wave_functions)}."
            )

        return sound_wave_functions[self.sound_wave_template](f)

    def gw_turb(self, f):
        if self.turbulence_template is None:
            return np.zeros_like(f, dtype=float)

        turbulence_functions = {
            "analytic_2009": self.gw_turb_analytic_2009,
        }

        if self.turbulence_template not in turbulence_functions:
            raise ValueError(
                f"Unknown turbulence template: {self.turbulence_template}. "
                f"Allowed values are: {sorted(turbulence_functions)}."
            )

        return turbulence_functions[self.turbulence_template](f)

    def gw_coll(self, f):
        if self.collision_template is None:
            return np.zeros_like(f, dtype=float)

        collision_functions = {
            "semi-analytic_2022": self.gw_coll_semi_analytic_2022,
        }

        if self.collision_template not in collision_functions:
            raise ValueError(
                f"Unknown collision template: {self.collision_template}. "
                f"Allowed values are: {sorted(collision_functions)}."
            )

        return collision_functions[self.collision_template](f)

    def gw_total(self, f):
        return self.gw_sw(f) + self.gw_turb(f) + self.gw_coll(f)

    def report(self, *detectors):
        report = {}

        if self.sound_wave_template is None:
            report["Peak amplitude (sound waves)"] = 0.0
            report["Peak frequency (sound waves)"] = 0.0
        elif self.sound_wave_template == "sgbp_lattice_2017":
            report["Peak amplitude (sound waves)"] = (
                self.peak_amplitude_sw_sgbp_lattice_2017
            )
            report["Peak frequency (sound waves)"] = (
                self.peak_frequency_sw_sgbp_lattice_2017
            )
        elif self.sound_wave_template == "dbpl_sound_shell":
            report["Peak amplitude (sound waves)"] = (
                self.peak_amplitude_sw_dbpl_sound_shell()
            )
            report["Peak frequency (sound waves)"] = (
                self.peak_frequency_sw_dbpl_sound_shell
            )
            report["Bubble separation break frequency (sound waves)"] = (
                self.bubble_separation_break_frequency_sw_dbpl_sound_shell
            )
        elif self.sound_wave_template == "semi-analytic_2022":
            report['Peak amplitude (sound waves)'] = self.peak_amplitude_sw_semi_analytic_2022
            report['Peak frequency (sound waves)'] = (
                self.peak_frequency_sw_semi_analytic_2022
            )
        elif self.sound_wave_template == "higgsless_2024":
            report['Peak amplitude (sound waves)'] = self.peak_amplitude_sw_higgsless_2024
            report['Peak frequency (sound waves)'] = (
                self.peak_frequency_sw_higgsless_2024
            )           
        else:
            raise ValueError(
                f"Unknown sound-wave template: {self.sound_wave_template}."
            )

        if self.turbulence_template is None:
            report["Peak amplitude (turbulence)"] = 0.0
            report["Peak frequency (turbulence)"] = 0.0
        else:
            report["Peak amplitude (turbulence)"] = (
                self.peak_amplitude_turb_analytic_2009
            )
            report["Peak frequency (turbulence)"] = (
                self.peak_frequency_turb_analytic_2009
            )

        if self.collision_template is None:
            report["Peak amplitude (collisions)"] = 0.0
            report["Peak frequency (collisions)"] = 0.0
        elif self.collision_template == "semi-analytic_2022":
            report["Peak amplitude (collisions)"] = self.peak_amplitude_coll_semi_analytic_2022
            report["Peak frequency (collisions)"] = self.peak_frequency_coll_semi_analytic_2022

        report["Signal-to-Noise Ratio"] = {
            d.label: d.SNR(self.gw_total) for d in detectors
        }
        report["Bubble wall velocity"] = self.bubble_wall_velocity
        report["Transition temperature"] = self.transition_temp
        report["Redshift temperature"] = self.redshift_temp
        report["Kinetic energy fraction"] = self.kinetic_energy_fraction
        report["Upsilon"] = self.upsilon
        report["Length scale"] = self.length_scale
        return report

    def plot(self, frequencies, detectors=None, ptas=None, ax=None):
        if ax is None:
            ax = plt.gca()

        if detectors is not None:
            for detector in detectors:
                ax.loglog(frequencies, detector(frequencies), label=detector.label)

        if ptas is not None:
            for i, pta in enumerate(ptas):
                pta.plot(ax, color=f"C{i}")

        ax.loglog(frequencies, self.gw_total(frequencies), label="total")
        ax.loglog(frequencies, self.gw_sw(frequencies), label="sw")
        ax.loglog(frequencies, self.gw_turb(frequencies), label="turb")
        ax.loglog(frequencies, self.gw_coll(frequencies), label="coll")
        ax.legend(scatterpoints=1)
        ax.set_ylabel("Amplitude")
        ax.set_xlabel("Frequency (Hz)")


def extract_relevant_transitions(report: dict) -> dict:
    """
    @returns All transitions that are part of valid transition paths
    """
    relevant = []

    for path in report["paths"]:
        if path["valid"]:
            relevant += path["transitions"]

    return {k: report["transitions"][k] for k in relevant}


def valid_transition_ids(
    transition_report: dict,
    include_all_transitions_with_perc_temp=False,
) -> list[str]:
    """Return GW-eligible transition IDs from valid cosmological paths."""
    return [
        str(transition_id)
        for transition_id, transition in extract_relevant_transitions(
            transition_report
        ).items()
        if include_all_transitions_with_perc_temp
        or transition.get("decreasing_v_phys_p") is True
    ]


def transitions_with_percolation_temperature(
    transition_report: dict,
) -> list[str]:
    """Return every transition ID with a conventional percolation temperature."""
    return [
        str(transition_id)
        for transition_id, transition in transition_report["transitions"].items()
        if transition.get("T_p") is not None
    ]


def transition_diagnostics(transition: dict) -> dict:
    """Describe completion and physical-volume checks at percolation."""
    warnings = []
    if transition.get("T_f") is None:
        warnings.append(
            "This transition has no completion temperature and does not reach "
            "the specified completion threshold in the analysed range."
        )

    decreasing_at_percolation = transition.get("decreasing_v_phys_p")
    decreasing_temperature = transition.get("T_decreasing_v_phys")
    if decreasing_at_percolation is False:
        if decreasing_temperature is None:
            warnings.append(
                "The physical false-vacuum volume is not decreasing at T_p, "
                "and no temperature at which it begins decreasing was found "
                "in the analysed range. Cosmic expansion is at least keeping "
                "pace with conversion of the false vacuum, so true percolation "
                "and widespread bubble collisions are not expected in this "
                "range. Global completion cannot occur while this persists. "
                "The results of the GW analysis here are then not reliable "
                "and significant gravitational wave signals are not expected."
            )
        else:
            warnings.append(
                "The physical false-vacuum volume is not decreasing at T_p. "
                "Cosmic expansion may therefore prevent true percolation, "
                "where bubbles collide across space, making significant GW "
                "production questionable. The physical false-vacuum volume "
                "does, however, begin decreasing later in the analysed "
                "evolution, and this could be investigated in more detail."
            )

    return {
        "Completion temperature exists": transition.get("T_f") is not None,
        "Physical false-vacuum volume decreasing at T_p": (
            decreasing_at_percolation
        ),
        "Temperature where physical false-vacuum volume begins decreasing": (
            decreasing_temperature
        ),
        "Warnings": warnings,
    }


class GWAnalyser:
    """
    Analyze gravitational wave signals from every transition in cosmological history
    """

    def __init__(
        self,
        potential,
        phase_history,
        phase_structure=None,
        phase_tracer_file=None,
        force_relevant=False,
        transition_ids=None,
        source_temperatures=None,
        **kwargs,
    ):
        if phase_tracer_file is not None:
            phase_structure = read_phase_tracer(phase_tracer_file=phase_tracer_file)

        if transition_ids is not None:
            transition_ids = [str(transition_id) for transition_id in transition_ids]
            relevant_transitions = {
                transition_id: phase_history["transitions"][transition_id]
                for transition_id in transition_ids
            }
        elif force_relevant:
            relevant_transitions = phase_history["transitions"]
        else:
            relevant_transitions = extract_relevant_transitions(phase_history)

        if not relevant_transitions:
            raise RuntimeError("No relevant transition detected in the phase history")

        gw_kwargs = read_gw_template_choices()
        gw_kwargs.update(kwargs)
        source_temperatures = {
            str(k): v for k, v in (source_temperatures or {}).items()
        }

        self.phase_structure = phase_structure
        self.potential = potential
        self.transition_reports = relevant_transitions
        self.gw_kwargs = gw_kwargs

        self.gws = {
            k: AnalyseIndividualTransition(
                phase_structure,
                v,
                potential,
                source_temperature=source_temperatures.get(k),
                **gw_kwargs,
            )
            for k, v in relevant_transitions.items()
        }

    def transition_at_temperature(self, transition_id, temperature):
        """Analyse one transition at a chosen physical temperature."""
        transition_id = str(transition_id)
        return AnalyseIndividualTransition(
            self.phase_structure,
            self.transition_reports[transition_id],
            self.potential,
            source_temperature=temperature,
            **self.gw_kwargs,
        )

    def _report_at_temperature(self, transition_id, temperature, *detectors):
        """Report all scan quantities for one transition temperature."""
        transition_id = str(transition_id)
        transition_report = self.transition_reports[transition_id]
        analysis = self.transition_at_temperature(transition_id, temperature)
        result = analysis.report(*detectors)
        result["False vacuum fraction"] = analysis.Pf
        result["Mean bubble separation"] = interpolate_transition_report(
            transition_report, "bubble_separation", temperature
        )
        result["Mean bubble radius"] = interpolate_transition_report(
            transition_report, "bubble_radius", temperature
        )
        result["Beta"] = interpolate_transition_report(
            transition_report, "beta", temperature
        )
        result["Hubble constant"] = interpolate_transition_report(
            transition_report, "H", temperature
        )
        result["Beta/H"] = result["Beta"] / result["Hubble constant"]

        propagation_velocity = max(
            analysis.bubble_wall_velocity,
            analysis.hydro_transition_temp.soundSpeedFalse,
        )
        conversion = (8 * np.pi) ** (1 / 3) * propagation_velocity
        result["Mean bubble separation from beta"] = (
            conversion / result["Beta"]
            if np.isfinite(result["Beta"]) and result["Beta"] > 0
            else np.nan
        )
        result["Beta/H from mean bubble separation"] = (
            conversion
            / result["Mean bubble separation"]
            / result["Hubble constant"]
            if np.isfinite(result["Mean bubble separation"])
            and result["Mean bubble separation"] > 0
            and np.isfinite(result["Hubble constant"])
            and result["Hubble constant"] > 0
            else np.nan
        )
        return result

    def temperature_scan_report(self, transition_id, *detectors):
        """Evaluate GWs over the full valid sampled temperature history."""
        transition_id = str(transition_id)
        transition_report = self.transition_reports[transition_id]

        # Keep all temperatures with a finite, positive mean bubble separation.
        temperatures = []
        for temperature, separation in zip(
            transition_report["T"],
            transition_report["bubble_separation"],
        ):
            if np.isfinite(separation) and separation > 0:
                temperatures.append(temperature)

        temperatures.sort(reverse=True)
        if not temperatures:
            raise RuntimeError(
                "No finite, positive mean bubble separation was found for "
                f"transition {transition_id}"
            )

        return {
            "Highest sampled temperature": temperatures[0],
            "Lowest sampled temperature": temperatures[-1],
            "Milestone temperatures": {
                key: transition_report.get(key)
                for key in ("T_gamma", "T_n", "T_p", "T_e", "T_f")
            },
            "Results": [
                self._report_at_temperature(transition_id, temperature, *detectors)
                for temperature in temperatures
            ],
        }

    def temperature_scan_report_for_transition_ids(self, transition_ids, *detectors):
        """Return full temperature scans for selected transitions."""
        return {
            str(transition_id): self.temperature_scan_report(
                transition_id, *detectors
            )
            for transition_id in transition_ids
        }

    @staticmethod
    def _sampled_range(results, key):
        """Return sampled extrema and the temperatures where they occur."""
        finite_results = [result for result in results if np.isfinite(result[key])]
        minimum = min(finite_results, key=lambda result: result[key])
        maximum = max(finite_results, key=lambda result: result[key])
        return {
            "Minimum": minimum[key],
            "Maximum": maximum[key],
            "Temperature at minimum": minimum["Transition temperature"],
            "Temperature at maximum": maximum["Transition temperature"],
        }

    def temperature_uncertainty_report(
        self, transition_id, *detectors, scan_report=None
    ):
        """Return sampled prediction ranges from Pf=0.9 to completion."""
        transition_id = str(transition_id)
        transition_report = self.transition_reports[transition_id]
        T_f = transition_report.get("T_f")
        if T_f is None:
            raise ValueError(
                "Cannot calculate temperature uncertainty without a completion "
                "temperature"
            )

        start_temperature = _temperature_at_false_vacuum_fraction(
            transition_report, TEMPERATURE_UNCERTAINTY_START_PF
        )
        if T_f > start_temperature:
            raise ValueError(
                f"Completion temperature T_f={T_f} is above the Pf="
                f"{TEMPERATURE_UNCERTAINTY_START_PF} start temperature "
                f"T={start_temperature}"
            )

        if scan_report is None:
            temperatures = [
                temperature
                for temperature, separation in zip(
                    transition_report["T"],
                    transition_report["bubble_separation"],
                )
                if T_f <= temperature <= start_temperature
                and np.isfinite(separation)
                and separation > 0
            ]
            results = [
                self._report_at_temperature(
                    transition_id, temperature, *detectors
                )
                for temperature in temperatures
            ]
        else:
            results = [
                result
                for result in scan_report["Results"]
                if T_f <= result["Transition temperature"] <= start_temperature
            ]

        for boundary in (start_temperature, T_f):
            if not any(
                result["Transition temperature"] == boundary
                for result in results
            ):
                separation = interpolate_transition_report(
                    transition_report, "bubble_separation", boundary
                )
                if not np.isfinite(separation) or separation <= 0:
                    raise ValueError(
                        "Cannot evaluate the temperature-uncertainty endpoint "
                        f"T={boundary}: the interpolated mean bubble separation "
                        f"is {separation}"
                    )
                results.append(
                    self._report_at_temperature(
                        transition_id, boundary, *detectors
                    )
                )

        results.sort(key=lambda result: result["Transition temperature"], reverse=True)
        if not results:
            raise RuntimeError(
                "No valid temperatures in the uncertainty interval "
                f"[{T_f}, {start_temperature}] for transition {transition_id}"
            )

        scalar_keys = [
            key
            for key, value in results[0].items()
            if key not in ("Transition temperature", "Signal-to-Noise Ratio")
            and np.isscalar(value)
        ]
        ranges = {
            key: self._sampled_range(results, key)
            for key in scalar_keys
            if any(np.isfinite(result[key]) for result in results)
        }
        snr_ranges = {
            detector: self._sampled_range(
                [
                    {
                        "Transition temperature": result["Transition temperature"],
                        detector: result["Signal-to-Noise Ratio"][detector],
                    }
                    for result in results
                ],
                detector,
            )
            for detector in results[0]["Signal-to-Noise Ratio"]
        }
        if snr_ranges:
            ranges["Signal-to-Noise Ratio"] = snr_ranges

        return {
            "Start false-vacuum fraction": TEMPERATURE_UNCERTAINTY_START_PF,
            "Start temperature": start_temperature,
            "Completion false-vacuum fraction threshold": transition_report.get(
                "completion_threshold"
            ),
            "Completion temperature": T_f,
            "Highest evaluated temperature": results[0]["Transition temperature"],
            "Lowest evaluated temperature": results[-1]["Transition temperature"],
            "Extrema are over sampled and interpolated endpoint evaluations": True,
            "Ranges": ranges,
        }

    def temperature_uncertainty_report_for_transition_ids(
        self, transition_ids, *detectors, scan_reports=None
    ):
        """Return temperature-uncertainty ranges for selected transitions."""
        scan_reports = scan_reports or {}
        return {
            str(transition_id): self.temperature_uncertainty_report(
                transition_id,
                *detectors,
                scan_report=scan_reports.get(str(transition_id)),
            )
            for transition_id in transition_ids
        }

    def report_for_transition_ids(self, transition_ids, *detectors):
        transition_ids = {str(i) for i in transition_ids}

        gws = {k: v for k, v in self.gws.items() if k in transition_ids}
        reports = {k: v.report(*detectors) for k, v in gws.items()}

        if len(gws) > 0:
            reports["Combined"] = {}
            reports["Combined"]["Signal-to-Noise Ratio"] = {
                d.label: d.SNR(
                    lambda f: np.sum([g.gw_total(f) for g in gws.values()], axis=-1)
                )
                for d in detectors
            }

        return reports

    def report(self, *detectors):
        """
        @returns Data on GW spectrum
        """
        reports = {k: v.report(*detectors) for k, v in self.gws.items()}
        reports["Combined"] = {}
        reports["Combined"]["Signal-to-Noise Ratio"] = {
            d.label: d.SNR(self.gw_total) for d in detectors
        }
        return reports

    def plot(self, frequencies=None, detectors=None, ptas=None, show=False):
        """
        @returns Figure of plot of data on GW spectrum
        """
        return self.plot_for_transition_ids(
            self.gws, frequencies, detectors, ptas, show
        )

    def plot_for_transition_ids(
        self,
        transition_ids,
        frequencies=None,
        detectors=None,
        ptas=None,
        show=False,
    ):
        """Plot GW spectra for selected transitions."""
        if frequencies is None:
            frequencies = np.logspace(-11, 3, 1000)

        selected = [self.gws[str(i)] for i in transition_ids]
        n = len(selected)
        fig, ax = plt.subplots(n)

        if n <= 1:
            ax = [ax]

        for a, gw in zip(ax, selected):
            gw.plot(frequencies, detectors, ptas, ax=a)

        if show:
            plt.show()

        return fig

    def gw_total(self, f):
        return np.sum([g.gw_total(f) for g in self.gws.values()], axis=-1)

    def gw_sw(self, f):
        return np.sum([g.gw_sw(f) for g in self.gws.values()], axis=-1)

    def gw_turb(self, f):
        return np.sum([g.gw_turb(f) for g in self.gws.values()], axis=-1)

    def gw_coll(self, f):
        return np.sum([g.gw_coll(f) for g in self.gws.values()], axis=-1)
