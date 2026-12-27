"""
Transition analysis
=====================
"""

from __future__ import annotations

import logging
from typing import Union

import numpy as np
from cosmoTransitions.helper_functions import IntegrationError
from cosmoTransitions.pathDeformation import DeformationError
from cosmoTransitions.tunneling1D import PotentialError
from scipy.interpolate import BarycentricInterpolator

from .integration import LinearHelper, CubedHelper
from .phase_structure import Phase
from .. import action
from ..gws import hydrodynamics
from ..gws.hydrodynamics import HydroVars, hubble_squared_from_energy_density


logger = logging.getLogger(__name__)

# Absolute error in the exponent of the thermal nucleation rate.
MAX_FIT_EXPONENT_ERROR = 1.0


class ActionSample:
    """
    Container for action sample data
    """

    def __init__(self, T=None, S3=None):
        self.T = T
        self.S3 = S3

    @property
    def SonT(self):
        return None if not self.is_valid else self.S3 / self.T

    @property
    def is_valid(self):
        return (
            self.S3 is not None
            and self.T is not None
            and self.S3 > 0.0
            and self.T > 0.0
        )

    def copy(self):
        return ActionSample(self.T, self.S3)


PD_DEFAULT_SETTINGS = {
    "verbose": False,
    "maxiter": 20,
    "tunneling_findProfile_params": {"phitol": 1e-8, "xtol": 1e-8},
    "V_spline_samples": 100,
}


class ActionSampler:
    def __init__(
        self,
        transitionAnalyser: "TransitionAnalyser",
        minSonTThreshold: float,
        maxSonTThreshold: float,
        toleranceSonT: float,
        stepSizeMax=0.95,
        action_ct=False,
        force_on_axis=False,
        **kwargs,
    ):
        """
        @param force_on_axis
        Whether a phase with a field value very close to zero compared to its characteristic value should be forced to
        zero after optimisation, in preparation for action evaluation. This may reduce the effect of numerical errors
        during optimisation. E.g. the field configuration for a phase might have phi1 = 1e-5, whereas it should be
        identically zero. The phase is then shifted to phi1 = 0 before the action is evaluated
        """

        # Copy properties for concision.
        self.transitionAnalyser = transitionAnalyser
        self.potential = transitionAnalyser.potential
        self.fromPhase = transitionAnalyser.fromPhase
        self.toPhase = transitionAnalyser.toPhase
        self.Tmin = transitionAnalyser.Tmin
        self.Tmax = transitionAnalyser.Tmax
        self.action_ct = action_ct
        self.fit_accepted = None
        self.force_on_axis = force_on_axis
        self.pd_settings = PD_DEFAULT_SETTINGS | kwargs

        self.T = []
        self.SonT = []

        self.subT = []
        self.subSonT = []
        self.subRhof = []
        self.subRhot = []

        self.lower_s_on_t_data = []

        self.stepSize = -1
        self.stepSizeMax = stepSizeMax

        self.minSonTThreshold = minSonTThreshold
        self.maxSonTThreshold = maxSonTThreshold
        self.toleranceSonT = toleranceSonT

    def set_step_size(self, low=None, mid=None, high=None):
        lowT = self.T[-1] if low is None else low.T
        midT = self.T[-2] if mid is None else mid.T
        highT = self.T[-3] if high is None else high.T
        lowSonT = self.SonT[-1] if low is None else low.SonT
        midSonT = self.SonT[-2] if mid is None else mid.SonT
        highSonT = self.SonT[-3] if high is None else high.SonT

        # Check for linearity. Create a line between the lowest and highest temperature points, and check how far from
        # the average value the middle temperature point is.
        interpValue = lowSonT + (highSonT - lowSonT) * (midT - lowT) / (highT - lowT)
        linearity = 1 - 2 * abs(midSonT - interpValue) / abs(highSonT - lowSonT)

        if self.stepSize == -1:
            self.stepSize = min(
                self.stepSizeMax, 1 - (abs(midSonT - lowSonT) / midSonT)
            )

        # This gives (lin, stepFactor): (0.99, 1.0315), (0.98, 0.9186), (0.94, 0.8) and 0.5 for lin <= 0.8855.
        stepFactor = max(0.5, 0.8 + 0.4 * ((linearity - 0.94) / (1 - 0.94)) ** 3)
        self.stepSize = min(self.stepSizeMax, 1 - stepFactor * (1 - self.stepSize))

    def next_sample(
        self, sampleData: ActionSample, Gamma: list[float], numBubbles: float
    ) -> (bool, str):
        # If we are already near the minimum temperature allowed for phase transitions in this potential, we assume the
        # transition will not progress from here. Or, if it does, we cannot accurately determine its progress due to
        # external effects (like other cosmological events) that we don't handle.
        if len(self.T) > 0 and sampleData.T <= self.potential.minimum_temperature:
            return False, "Reached minimum temperature"

        # Keep samples positive when the transition's lower bound is zero.
        numerical_floor = (
            1e-12 * self.potential.get_temperature_scale()
            if self.Tmin == 0
            else 0.0
        )

        # Remove all stored data points whose temperature is larger than the last sampled temperature.
        while (
            len(self.lower_s_on_t_data) > 0
            and self.lower_s_on_t_data[-1].T >= self.T[-1]
        ):
            self.lower_s_on_t_data.pop()

        # Construct a quadratic BarycentricInterpolator interpolant from the three most recent action samples.
        interp = BarycentricInterpolator(self.T[-3:], self.SonT[-3:])
        # Extrapolate with the same step size as between the last two samples.
        Tnew = max(
            self.Tmin * 1.001, 2 * self.T[-1] - self.T[-2], numerical_floor
        )
        SonTnew = interp(Tnew)

        # If we are sampling the same point because we've reached Tmin, then the transition cannot progress any
        # further.
        Tmin_buffer = 1e-3
        numeric_tol = 1e-8
        if self.T[-1] <= max(
            self.Tmin * (1.0 + Tmin_buffer), numerical_floor
        ) + numeric_tol:
            logger.debug(
                "Already sampled near Tmin ={}. Transition analysis halted",
                sampleData.T,
            )
            return False, "Reached Tmin"

        # Determine the nucleation rate for nearby temperatures under the assumption that quadratic extrapolation is
        # appropriate.

        GammaNew = self.transitionAnalyser.gamma_rate(Tnew, SonTnew)
        GammaCur = self.transitionAnalyser.gamma_rate(self.T[-1], self.SonT[-1])
        GammaPrev = self.transitionAnalyser.gamma_rate(self.T[-2], self.SonT[-2])

        def nearMaxNucleation() -> bool:
            dSdTnew = (self.SonT[-1] - SonTnew) / (self.T[-1] - Tnew)
            dSdT = (self.SonT[-2] - self.SonT[-1]) / (self.T[-2] - self.T[-1])
            # If the relative derivative is changing rapidly, then we are near the minimum.
            # TODO: given the exponential curve, might need to change this derivative test.
            derivTest = dSdTnew / dSdT < 0.8 if dSdT > 0 else dSdTnew / dSdT > 1.25
            return GammaNew > 0 and (
                GammaNew / GammaCur < 0.8 * GammaCur / GammaPrev or derivTest
            )

        def step_factor():
            nearMaxFactor = 0.7

            if numBubbles < 1e-4:
                if GammaNew < GammaCur:
                    return 2.0

                if nearMaxNucleation():
                    return nearMaxFactor

                extraBubbles = self.extra_bubbles(Tnew, SonTnew)

                if extraBubbles + numBubbles > 1e-4:
                    if extraBubbles > numBubbles * 10:
                        if extraBubbles > numBubbles * 100:
                            return 0.5
                        return 0.75
                    if extraBubbles < numBubbles:
                        return 2.0
                if extraBubbles + numBubbles < 1e-5:
                    return 2.0
                return 1.5

            if numBubbles < 0.1:
                if GammaNew < GammaCur:
                    return 1.4

                if nearMaxNucleation():
                    return nearMaxFactor

                extraBubbles = self.extra_bubbles(Tnew, SonTnew)

                if extraBubbles > numBubbles * 5:
                    if extraBubbles > numBubbles * 25:
                        return 0.5
                    return 0.75

                if extraBubbles < numBubbles:
                    return 1.4

            if numBubbles < 1:
                if GammaNew < GammaCur:
                    return 1.1

                if nearMaxNucleation():
                    return nearMaxFactor

                extraBubbles = self.extra_bubbles(Tnew, SonTnew)

                if extraBubbles > 0.2 * numBubbles:
                    if extraBubbles > 0.5 * numBubbles:
                        return 0.5
                    return 0.75

                if extraBubbles < 0.1 * numBubbles:
                    return 1.2

            if GammaNew < GammaCur:
                if GammaCur < GammaPrev:
                    if GammaNew < 1e-3 * max(Gamma):
                        return 1.5
                    return 1.2
                # Found minimum of Gamma, sample more densely.
                return 0.6

            if numBubbles < 100:
                if nearMaxNucleation():
                    return nearMaxFactor

                extraBubbles = self.extra_bubbles(Tnew, SonTnew)

                if numBubbles < 10:
                    if extraBubbles < numBubbles:
                        if extraBubbles < 0.5 * numBubbles:
                            return 3.0
                        return 2.0
                    if extraBubbles < 2 * numBubbles:
                        return 2.0
                return 1.5
            return 1

        stepFactor = step_factor()

        if numBubbles < 1 and SonTnew < 160:
            if stepFactor > 1:
                stepFactor = 1 + 0.85 * (stepFactor - 1)
            else:
                stepFactor *= 0.85

        Tnew = max(
            self.Tmin * 1.001,
            numerical_floor,
            self.T[-1]
            - max(
                stepFactor * (self.T[-2] - self.T[-1]),
                self.potential.minimum_temperature,
            ),
        )

        # Prevent large steps near T=Tmin causing large errors in the interpolated action from affecting ultracooled
        # transitions.
        if (Tnew - self.Tmin) < 0.5 * (self.T[-1] - self.Tmin) and (
            self.T[-1] - self.Tmin
        ) > 5.0:
            Tnew = 0.5 * (self.Tmin + self.T[-1])

        # Hack for better resolution in supercool GW plots.
        # maxStep = 0.1 # BP1 and BP2
        # maxStep = 0.3 # BP3 and BP4

        # if abs(Tnew - self.T[-1]) > maxStep:
        #     Tnew = self.T[-1] - maxStep

        sampleData.T = Tnew

        sampleData.S3 = self.evaluate_action(sampleData.T)

        if not sampleData.is_valid:
            logger.info(
                "Failed to evaluate action at trial temperature T = {}", sampleData.T
            )
            return False, f"Action failed: T = {sampleData.T}. S3 = {sampleData.S3}"

        self.T.append(sampleData.T)
        self.SonT.append(sampleData.SonT)

        return True, "Success"

    def extra_bubbles(self, Tnew: float, SonTnew: float) -> float:
        extraBubbles = 0
        numPoints = 20

        TList = np.linspace(self.T[-1], Tnew, numPoints)
        # TODO: replace with quadratic interpolation.
        SonTList = np.linspace(self.SonT[-1], SonTnew, numPoints)
        GammaList = self.transitionAnalyser.gamma_rate(TList, SonTList)
        energyStart = hydrodynamics.cosmological_energy_density(
            self.fromPhase,
            self.toPhase,
            self.potential,
            TList[0],
            self.transitionAnalyser.ground_state_energy_density,
        )
        energyEnd = hydrodynamics.cosmological_energy_density(
            self.fromPhase,
            self.toPhase,
            self.potential,
            TList[-1],
            self.transitionAnalyser.ground_state_energy_density,
        )
        # TODO: replace with quadratic interpolation.
        energyDensityList = np.linspace(energyStart, energyEnd, numPoints)
        HList = hubble_squared_from_energy_density(energyDensityList)
        integrandList = [
            GammaList[i] / (TList[i] * HList[i] ** 2) for i in range(numPoints)
        ]

        for i in range(1, numPoints):
            extraBubbles += (
                0.5
                * (integrandList[i] + integrandList[i - 1])
                * (TList[i - 1] - TList[i])
            )

        return extraBubbles

    def num_sub_samples(self, minSonTThreshold, maxSonTThreshold):
        # Interpolate between the last two sample points, creating a densely sampled line which we can integrate.
        # Increase the sampling density as S/T decreases as we need greater resolution for S/T where the nucleation
        # probability rises exponentially.
        # TODO: make the number of interpolation samples have some physical motivation (e.g. ensure that the true
        # vacuum fraction can change by no more than 0.1% of its current value across each sample).
        quick_factor = 1.0
        action_factor = abs(self.SonT[-2] / self.SonT[-1] - 1) / (
            1 - minSonTThreshold / maxSonTThreshold
        )
        dTFactor = abs(min(2, self.T[-2] / self.T[-1]) - 1) / (
            1 - self.Tmin / self.T[0]
        )
        num_samples = max(
            1, int(quick_factor * (2 + np.sqrt(1000 * (action_factor + dTFactor))))
        )
        logger.debug("Num samples: {}, {},g {}", num_samples, action_factor, dTFactor)
        return num_samples

    def insert_lower_s_on_t_data(self, data):
        """
        Insert data into lower_s_on_t_data, maintaining the sorted order
        """
        idx = np.searchsorted([d.T for d in self.lower_s_on_t_data], data.T)
        self.lower_s_on_t_data.insert(idx, data)

    def _field_configurations(self, T):
        from_field_config = self.fromPhase.find_phase_at_t(T, self.potential)
        to_field_config = self.toPhase.find_phase_at_t(T, self.potential)
        field_separation_scale = 0.001 * self.potential.get_field_scale()

        if np.linalg.norm(from_field_config - to_field_config) < field_separation_scale:
            raise RuntimeError(
                f"From/to phases merged after optimisation at T={T}. "
                f"Separation < {field_separation_scale}."
            )

        if self.force_on_axis:
            for i in range(from_field_config.size):
                if abs(from_field_config[i]) < field_separation_scale:
                    from_field_config[i] = 0.0
                if abs(to_field_config[i]) < field_separation_scale:
                    to_field_config[i] = 0.0

        return from_field_config, to_field_config

    def _validate_fit(self, fit, usage):
        # Check before accepting any fitted sample so a rejection cannot leave
        # a partly fitted nucleation history in the integration.
        target = 0.5 * (self.minSonTThreshold + self.maxSonTThreshold)
        points = fit.validation_points(self.Tmin, self.Tmax, target)
        if not points:
            return False
        for T, fitted in points:
            try:
                vacua = self._field_configurations(T)
                usage["direct_validation"] += 1
                direct = self.evaluate_action_supplied(T, *vacua)
            except (
                RuntimeError, ValueError, ArithmeticError, IntegrationError,
                DeformationError, PotentialError, action.cppyy.gbl.std.runtime_error,
            ) as exc:
                logger.warning("Action fit validation failed at T=%g: %s", T, exc)
                return False
            if direct is None or not np.isfinite(direct) or direct <= 0:
                return False
            if abs(fitted - direct) / T > MAX_FIT_EXPONENT_ERROR:
                logger.warning("Rejecting action fit at T=%g: fitted S3/T=%g, direct=%g", T, fitted / T, direct / T)
                return False
        return True

    def _fitted_action(self, T):
        usage = self.transitionAnalyser.properties.action_fit_usage
        fit = self.transitionAnalyser.action_fit
        if fit is None:
            if usage is not None:
                usage["direct_no_fit"] += 1
            return None
        if not fit.contains(T):
            usage["direct_outside_fit"] += 1
            return None
        value = fit.evaluate(T)
        if value is None:
            usage["direct_invalid_fit"] += 1
            return None
        if self.fit_accepted is None:
            self.fit_accepted = self._validate_fit(fit, usage)
        if not self.fit_accepted:
            usage["direct_rejected_fit"] += 1
            return None
        usage["fitted"] += 1
        return value

    def evaluate_action(self, T) -> float:
        """Return S3 for the requested temperature."""
        from_field_config, to_field_config = self._field_configurations(T)
        fitted = self._fitted_action(T)
        if fitted is not None:
            return fitted
        return self.evaluate_action_supplied(T, from_field_config, to_field_config)

    def evaluate_action_supplied(self, T, false_vacuum, true_vacuum) -> float:
        """
        @returns Action at specific temperature and between field configurations
        """
        if self.action_ct:
            return action.action_ct(
                self.potential, T, false_vacuum, true_vacuum, **self.pd_settings
            )
        return action.action_pt(
            self.potential, T, false_vacuum, true_vacuum, **self.pd_settings
        )


class CurveData:
    def __init__(self):
        self.desired_data = None
        self.below_data = None
        self.lower_action = []
        self.action_samples = []

    def set_desired_data(self, sample):
        self.desired_data = sample.copy()

    def set_below_data(self, sample):
        self.below_data = sample.copy()

    def append_lower_action(self, samples):
        self.lower_action += [s.copy() for s in samples]

    def append_action_samples(self, samples):
        self.action_samples += [s for s in samples if s[2]]


class LinearInterp:
    def __init__(self, x, target):
        self.factor = 0.0 if x[-1] == x[-2] else (target - x[-2]) / (x[-1] - x[-2])

    def __call__(self, z):
        return z[-2] + self.factor * (z[-1] - z[-2])


def estimate_action_minimum(temperature, action):
    """Estimate the last bracketed S3/T minimum, falling back to a sample."""
    temperature = np.asarray(temperature, dtype=float)
    action = np.asarray(action, dtype=float)
    valid = (
        np.isfinite(temperature) & np.isfinite(action)
        & (temperature > 0) & (action > 0)
    )
    indices = np.flatnonzero(valid)
    if not len(indices):
        return None, None
    lowest = indices[np.argmin(action[valid])]
    fallback = float(temperature[lowest]), float(action[lowest])
    if len(temperature) < 3 or not np.all(valid[-3:]):
        return fallback

    t0, t1, t2 = temperature[-3:]
    s0, s1, s2 = action[-3:]
    if not (t0 > t1 > t2 and s1 <= s0 and s1 <= s2):
        return fallback
    # Centre and scale temperature; the samples need not be equally spaced.
    scale = max(t0 - t1, t1 - t2)
    x0, x2 = (t0 - t1) / scale, (t2 - t1) / scale
    if min(x0, -x2) <= np.sqrt(np.finfo(float).eps):
        return fallback
    interp = BarycentricInterpolator([x0, 0, x2], [s0 - s1, 0, s2 - s1])
    _, slope, curvature = interp.derivatives(0, der=3)
    if not np.isfinite(slope) or not np.isfinite(curvature) or curvature <= 0:
        return fallback
    vertex = -slope / curvature
    value = s1 + float(interp(vertex))
    if not (
        np.isfinite(vertex) and np.isfinite(value)
        and x2 <= vertex <= x0 and 0 < value <= fallback[1]
    ):
        return fallback
    return float(t1 + scale * vertex), float(value)


class TransitionAnalyser:
    def __init__(
        self,
        potential,
        properties,
        fromPhase: Phase,
        toPhase: Phase,
        ground_state_energy_density: float | None,
        Tmin=None,
        Tmax=None,
        bubble_wall_velocity=None,
        action_ct=False,
        check_possible_completion=True,
        analyse_past_completion=False,
        allow_errors_tn=True,
        perc_threshold_pf=0.71,
        completion_threshold=1e-2,
        action_fit=None,
        record_action_fit=False,
    ):
        """
        Optimisation: check whether completion can occur before reaching T=0. If it cannot, stop the transition analysis.
        Whether transition analysis should continue after finding the completion temperature, all the way down to the
        lowest temperature for which the transition is possible. If this is false, transition analysis stops as soon as
        completion is found (default behaviour).
        """
        self.potential = potential
        self.properties = properties
        self.fromPhase = fromPhase
        self.toPhase = toPhase
        self.ground_state_energy_density = ground_state_energy_density
        self.Tmin = Tmin
        self.Tmax = Tmax
        self.default_bubble_wall_velocity = bubble_wall_velocity
        self.action_ct = action_ct
        self.action_fit = action_fit
        if record_action_fit or action_fit is not None:
            self.properties.action_fit_usage = dict(
                fitted=0, direct_no_fit=0, direct_outside_fit=0, direct_invalid_fit=0,
                direct_validation=0, direct_rejected_fit=0,
            )
        self.check_possible_completion = check_possible_completion
        self.analyse_past_completion = analyse_past_completion
        self.allow_errors_tn = allow_errors_tn

        self.properties.use_cj_velocity = bubble_wall_velocity is None
        self.properties.perc_threshold_pf = perc_threshold_pf
        self.properties.perc_threshold_vol_ext = -np.log(perc_threshold_pf)
        self.properties.completion_threshold = completion_threshold
        if ground_state_energy_density is None:
            self.properties.assumes_radiation_domination = True

        # A supplied bound can restrict the transition further, but cannot
        # override either phase's range or the potential's physical cutoff.
        self.Tmin = max(
            self.fromPhase.T[0],
            self.toPhase.T[0],
            self.potential.minimum_temperature,
            0.0 if Tmin is None else Tmin,
        )

        if self.Tmax is None:
            # The transition is not evaluated subcritically.
            self.Tmax = self.properties.T_c

        self.Tstep = max(
            0.0005 * min(self.fromPhase.T[-1], self.toPhase.T[-1]),
            0.0001 * self.potential.get_temperature_scale(),
        )

    def init_properties(self, hydroVars, T, SonT):
        """
        Initialise transition properties that are tracked as we
        trace temperature.
        """
        self.properties.bubble_num = [0.0]
        self.properties.bubble_num_bar = [0.0]
        self.properties.vol_ext = [0.0]
        self.properties.Pf = [1.0]
        self.properties.bubble_density = [0.0]
        self.properties.bubble_radius = [0.0]
        self.properties.beta = [None]
        self.properties.H = [hydroVars.hubble_constant]
        self.properties.bubble_wall_velocity = [self.bubble_wall_velocity(hydroVars)]
        self.properties.gamma = [self.gamma_rate(T, SonT)]
        self.properties.deriv_physical_volume = [3]
        self.properties.bubble_num_integrand = [
            self.bubble_num_integrand(self.properties.gamma[0], T, self.properties.H[0])
        ]
        self.properties.bubble_density_integrand = [
            self.density_integrand(
                self.properties.Pf[0], self.properties.gamma[0], T, self.properties.H[0]
            )
        ]
        self.properties.bubble_separation = [np.inf]

    def check_milestones(self):
        """
        Check whether any milestones reached (e.g. percolation and nucleation).
        If so, record properties (e.g. percolation temperature).
        """
        # Unit nucleation (including phantom bubbles)
        if self.properties.T_n is None and self.properties.bubble_num[-1] >= 1:
            self.properties.idx_n = len(self.properties.H) - 1
            li = LinearInterp(self.properties.bubble_num, 1)
            self.properties.action_3d_n = li(self.action_sampler.subSonT)
            self.properties.T_n = li(self.action_sampler.subT)
            self.properties.H_n = li(self.properties.H)
            self.properties.beta_n = li(self.properties.beta)
            self.properties.Treh_n = self.reheat_temperature(self.properties.T_n)

        # Unit nucleation (excluding phantom bubbles)
        if self.properties.T_nbar is None and self.properties.bubble_num_bar[-1] >= 1:
            self.properties.idx_nbar = len(self.properties.H) - 1
            li = LinearInterp(self.properties.bubble_num_bar, 1)
            self.properties.action_3d_nbar = li(self.action_sampler.subSonT)
            self.properties.T_nbar = li(self.action_sampler.subT)
            self.properties.H_nbar = li(self.properties.H)
            self.properties.beta_nbar = li(self.properties.beta)
            self.properties.Treh_nbar = self.reheat_temperature(self.properties.T_nbar)

        # Percolation
        if (
            self.properties.T_p is None
            and self.properties.vol_ext[-1] >= self.properties.perc_threshold_vol_ext
        ):
            self.properties.idx_p = len(self.properties.H) - 1
            li = LinearInterp(
                self.properties.vol_ext, self.properties.perc_threshold_vol_ext
            )
            self.properties.action_3d_p = li(self.action_sampler.subSonT)
            self.properties.T_p = li(self.action_sampler.subT)
            self.properties.H_p = li(self.properties.H)
            self.properties.beta_p = li(self.properties.beta)
            # Evaluate the transition strength directly at the interpolated
            # percolation temperature. Useful for output for users.
            self.properties.alpha_p = self.get_hydro_vars(
                self.properties.T_p
            ).alpha
            self.properties.decreasing_v_phys_p = bool(
                # don't want a numpy.bool
                self.properties.deriv_physical_volume[-1] < 0
            )
            self.properties.Treh_p = self.reheat_temperature(self.properties.T_p)
            self.properties.bubble_radius_p = li(self.properties.bubble_radius)
            self.properties.bubble_separation_p = li(self.properties.bubble_separation)
            self.properties.bubble_wall_velocity_p = li(
                self.properties.bubble_wall_velocity
            )

        # Pf = 1/e
        if self.properties.T_e is None and self.properties.vol_ext[-1] >= 1:
            self.properties.idx_e = len(self.properties.H) - 1
            li = LinearInterp(self.properties.vol_ext, 1)
            self.properties.action_3d_e = li(self.action_sampler.subSonT)
            self.properties.T_e = li(self.action_sampler.subT)
            self.properties.H_e = li(self.properties.H)
            self.properties.beta_e = li(self.properties.beta)
            self.properties.Treh_e = self.reheat_temperature(self.properties.T_e)
            self.properties.bubble_separation_e = li(self.properties.bubble_separation)
            self.properties.bubble_radius_e = li(self.properties.bubble_radius)
        # Completion
        if (
            self.properties.T_f is None
            and self.properties.Pf[-1] <= self.properties.completion_threshold
        ):
            self.properties.idx_f = len(self.properties.H) - 1
            li = LinearInterp(self.properties.Pf, self.properties.completion_threshold)
            self.properties.action_3d_f = li(self.action_sampler.subSonT)
            self.properties.T_f = li(self.action_sampler.subT)
            self.properties.Hf = li(self.properties.H)
            self.properties.beta_f = li(self.properties.beta)
            self.properties.decreasing_v_phys_f = bool(
                # don't want a numpy.bool
                self.properties.deriv_physical_volume[-1] < 0
            )
            self.properties.Treh_f = self.reheat_temperature(self.properties.T_f)
            self.properties.bubble_separation_f = li(self.properties.bubble_separation)
            self.properties.bubble_radius_f = li(self.properties.bubble_radius)
        # Physical volume of the false vacuum is decreasing
        if (
            self.properties.T_decreasing_v_phys is None
            and self.properties.deriv_physical_volume[-1] < 0
        ):
            self.properties.idx_decreasing_v_phys = len(self.properties.H) - 1
            li = LinearInterp(self.properties.deriv_physical_volume, 0)
            self.properties.T_decreasing_v_phys = li(self.action_sampler.subT)

        # Physical volume of the false vacuum is increasing *again*
        if (
            self.properties.T_decreasing_v_phys is not None
            and self.properties.T_increasing_v_phys is None
            and self.properties.deriv_physical_volume[-1] > 0
        ):
            self.properties.idx_increasing_v_phys = len(self.properties.H) - 1
            li = LinearInterp(self.properties.deriv_physical_volume, 0)
            self.properties.T_increasing_v_phys = li(self.action_sampler.subT)

    def finalize_properties(self):
        """
        Add properties once finished tracing temperature
        """
        self.properties.T = self.action_sampler.subT
        self.properties.action_3d = self.action_sampler.subSonT
        self.properties.gamma_eff = [
            p * g for p, g in zip(self.properties.Pf, self.properties.gamma)
        ]

        self.properties.idx_gamma = int(np.nanargmax(self.properties.gamma))
        self.properties.T_gamma = self.properties.T[self.properties.idx_gamma]

    def update_properties(self, hydrovars, SonT, T, dT):
        """
        Update properties at a new temperature
        """
        self.properties.H.append(hydrovars.hubble_constant)
        self.properties.bubble_wall_velocity.append(
            self.bubble_wall_velocity(hydrovars)
        )
        self.properties.gamma.append(self.gamma_rate(T, SonT))
        self.properties.bubble_num_integrand.append(
            self.bubble_num_integrand(
                self.properties.gamma[-1], T, self.properties.H[-1]
            )
        )
        self.properties.bubble_num.append(
            self.properties.bubble_num[-1]
            + 0.5
            * dT
            * (
                self.properties.bubble_num_integrand[-1]
                + self.properties.bubble_num_integrand[-2]
            )
        )
        # TODO: not a great derivative, can do better.
        self.properties.beta.append(
            self.properties.H[-1]
            * self.action_sampler.subT[-1]
            * (self.action_sampler.subSonT[-2] - self.action_sampler.subSonT[-1])
            / dT
        )

    def update_after_vac(self, data, T, dT, j):
        """
        Update properties at a new temperature that depend on the vacuum
        volume integral.
        """
        self.properties.vol_ext.append(4 / 3 * np.pi * data)
        self.properties.deriv_physical_volume.append(
            3 + T * (self.properties.vol_ext[-2] - self.properties.vol_ext[-1]) / dT
        )
        self.properties.Pf.append(np.exp(-self.properties.vol_ext[-1]))

        self.properties.bubble_density_integrand.append(
            self.density_integrand(
                self.properties.Pf[-1],
                self.properties.gamma[j],
                T,
                self.properties.H[j],
            )
        )
        self.properties.bubble_density.append(
            (T / (T + dT)) ** 3 * self.properties.bubble_density[-1]
            + 0.5
            * dT
            * T**3
            * (
                self.properties.bubble_density_integrand[-2]
                + self.properties.bubble_density_integrand[-1]
            )
        )

        self.properties.bubble_num_bar.append(
            self.properties.bubble_num_bar[-1]
            + 0.5
            * dT
            * (
                self.properties.bubble_num_integrand[j] * self.properties.Pf[-1]
                + self.properties.bubble_num_integrand[j - 1] * self.properties.Pf[-2]
            )
        )

        self.properties.bubble_separation.append(
            self.properties.bubble_density[-1] ** (-1 / 3)
            if self.properties.bubble_density[-1] != 0
            else np.inf
        )

    def update_after_rad(self, data):
        """
        Update properties at a new temperature that depend on the bubble
        radius integral.
        """
        self.properties.bubble_radius.append(data)

    def bubble_wall_velocity(self, hydrovars: HydroVars) -> float:
        """
        @returns Bubble wall velocity
        """
        if self.properties.use_cj_velocity:
            bubble_wall_velocity = hydrovars.cj_velocity
            if np.isnan(bubble_wall_velocity) or bubble_wall_velocity > 1.0:
                logger.warning(
                    "bubble_wall_velocity = {}. Adjusting to 1", bubble_wall_velocity
                )
                return 1.0
            return bubble_wall_velocity

        return self.default_bubble_wall_velocity

    def density_integrand(self, Pf, gamma, T, H):
        return Pf * gamma / (T**4 * H)

    def bubble_num_integrand(self, gamma, T, H):
        return gamma / (T * H**4)

    # TODO: need to handle subcritical transitions better. Shouldn't use integration if the max sampled action is well
    # below the nucleation threshold. Should treat the action as constant or linearise it and estimate transition
    # temperatures under that approximation.
    def analyse(self):
        # TODO: this should depend on the scale of the transition, so make it configurable.
        # Estimate the maximum significant value of S/T by finding where the instantaneous nucleation rate multiplied by
        # the maximum possible duration of the transition is O(1). This is highly conservative, but intentionally so
        # because we only sample maxSonTThreshold within some (loose) tolerance.
        maxSonTThreshold = self.estimate_max_significant_s_on_t() + 80
        minSonTThreshold = 80.0
        toleranceSonT = 3.0

        self.action_sampler = ActionSampler(
            self,
            minSonTThreshold,
            maxSonTThreshold,
            toleranceSonT,
            action_ct=self.action_ct,
        )

        sampleData = self.prime_transition_analysis()

        if sampleData is None:
            self.properties.error = "no nucleation window"
            self.properties.analysed = False
            return

        # Remove any lower_s_on_t_data points that are very close together. We don't need to sample the S/T curve extremely
        # densely (a spacing of 1 is more than reasonable), and doing so causes problems with the subsequent steps along
        # the curve TODO: to be fixed anyway!
        if self.action_sampler.lower_s_on_t_data:
            keepIndices = [len(self.action_sampler.lower_s_on_t_data) - 1]
            for i in range(len(self.action_sampler.lower_s_on_t_data) - 2, -1, -1):
                # Don't discard the point if it is separated in temperature from the almost degenerate S/T value already
                # stored.
                if (
                    abs(
                        self.action_sampler.lower_s_on_t_data[i].SonT
                        - self.action_sampler.lower_s_on_t_data[keepIndices[-1]].SonT
                    )
                    > 1
                    or abs(
                        self.action_sampler.lower_s_on_t_data[i].T
                        - self.action_sampler.lower_s_on_t_data[keepIndices[-1]].T
                    )
                    > self.potential.get_temperature_scale() * 0.001
                ):
                    keepIndices.append(i)
                else:
                    logger.debug(
                        "Removing stored lower S/T data {} because it is too close to {}",
                        self.action_sampler.lower_s_on_t_data[i],
                        self.action_sampler.lower_s_on_t_data[keepIndices[-1]],
                    )

            self.action_sampler.lower_s_on_t_data = [
                self.action_sampler.lower_s_on_t_data[i] for i in keepIndices
            ]

        # We finally have a temperature where S/T is not much smaller than the value we started with (which was close to
        # maxSonTThreshold). From here we can use the separation in these temperatures and S/T values to predict reasonable
        # temperatures to efficiently sample S/T in the range [minSonTThreshold, maxSonTThreshold] until the nucleation
        # temperature is found.

        # If we continue to assume linearity, we will overestimate the rate at which minSonTThreshold is reached. Therefore,
        # we can take large steps in temperature and dynamically update the step size based on the new prediction of when
        # minSonTThreshold will be reached. Further, we can adjust the step size based on how well the prediction matches
        # the observed value. If the prediction is good, we can increase the step size as the S/T curve must be close to
        # linear in this region. If the prediction is bad, the S/T must be noticeably non-linear in this region and thus we
        # need a smaller step size for accurate sampling.

        # =================================================
        # Calculate the maximum temperature result.
        # This gives a boundary condition for integration.

        # The temperature for which S/T is minimised. This is important for determining the bubble number density. If this
        # minimum S/T value is encountered after the percolation temperature, then it can be ignored. It is only important
        # if it occurs before percolation.

        req_init = True

        def outerFunction_trueVacVol(x):
            return self.properties.gamma[x] / (
                self.action_sampler.subT[x] ** 4 * self.properties.H[x]
            )

        def innerFunction_trueVacVol(x):
            return self.properties.bubble_wall_velocity[x] / self.properties.H[x]

        def outerFunction_avgBubRad(x):
            return (
                self.properties.gamma[x]
                * self.properties.Pf[x]
                / (self.action_sampler.subT[x] ** 4 * self.properties.H[x])
            )

        def innerFunction_avgBubRad(x):
            return self.properties.bubble_wall_velocity[x] / self.properties.H[x]

        def sampleTransformationFunction(x):
            return self.action_sampler.subT[x]

        # We need three (two) data points before we can initialise the integration helper for the true vacuum volume
        # (average bubble radius). We wait for four data points to be ready (see below for why), then initialise both at the
        # same time.
        integrator_true_vac_vol = None
        integrator_bubble_radius = None

        # The index in the simulation we're up to analysing. Note that we always sample 1 past this index so we can
        # interpolate between T[simIndex] and T[simIndex+1].
        simIndex = 0

        # Keep sampling until we have identified the end of the phase transition or that the transition doesn't complete.
        # If check_possible_completion is false we determine it does not complete only if we get to T=0 and it has not,
        # otherewise we can also determine this when could_complete returns false.
        while (
            req_init
            or (not self.check_possible_completion)
            or (len(self.properties.Pf) < 3)
            or self.could_complete(maxSonTThreshold + toleranceSonT)
        ):
            # Report the first minimum detected as temperature decreases.
            if (
                self.properties.action_3d_min is None
                and self.action_sampler.SonT[simIndex + 1]
                > self.action_sampler.SonT[simIndex]
            ):
                self.properties.Tmin, self.properties.action_3d_min = estimate_action_minimum(
                    self.action_sampler.T, self.action_sampler.SonT,
                )

            num_samples = self.action_sampler.num_sub_samples(
                minSonTThreshold, maxSonTThreshold
            )
            T = np.linspace(
                self.action_sampler.T[simIndex],
                self.action_sampler.T[simIndex + 1],
                num_samples,
            )

            # We can only use quadratic interpolation if we have at least 3 action samples, which occurs for simIndex > 0.
            if simIndex > 0:
                interp = BarycentricInterpolator(
                    self.action_sampler.T[simIndex - 1:],
                    self.action_sampler.SonT[simIndex - 1:],
                )
                SonT = interp(T)
            else:
                SonT = np.linspace(
                    self.action_sampler.SonT[simIndex],
                    self.action_sampler.SonT[simIndex + 1],
                    num_samples,
                )

            T1 = self.action_sampler.T[simIndex]
            T2 = self.action_sampler.T[simIndex + 1]
            hydroVars1 = self.get_hydro_vars(T1)
            hydroVars2 = self.get_hydro_vars(T2)
            hydroVarsInterp = [
                hydrodynamics.interpolate_hydro_vars(
                    # TODO expensive? why not just compute cf interpolate
                    hydroVars1,
                    hydroVars2,
                    t,
                )
                for t in T
            ]

            if req_init:
                self.action_sampler.subT.append(T[0])
                self.action_sampler.subSonT.append(SonT[0])
                self.action_sampler.subRhof.append(
                    hydroVarsInterp[0].energyDensityFalse
                )
                self.action_sampler.subRhot.append(hydroVarsInterp[0].energyDensityTrue)

                self.init_properties(
                    hydroVarsInterp[0],
                    self.action_sampler.T[0],
                    self.action_sampler.SonT[0],
                )
                req_init = False

            # ==========================================================================================================
            # Begin subsampling.
            # ==========================================================================================================

            # Don't handle the first element of the list, as it is either the boundary condition for the integration (if
            # this is the first integrated data point), or was handled as the last element of the previous data point.
            for i in range(1, len(T)):
                self.action_sampler.subT.append(T[i])
                self.action_sampler.subSonT.append(SonT[i])
                self.action_sampler.subRhof.append(
                    hydroVarsInterp[i].energyDensityFalse
                )
                self.action_sampler.subRhot.append(hydroVarsInterp[i].energyDensityTrue)

                # not equally spaced at gaps between subsamples
                dT = self.action_sampler.subT[-2] - self.action_sampler.subT[-1]

                self.update_properties(
                    hydroVarsInterp[i], SonT[i], T[i], dT
                )  # for all i > 0

                # The integration helper needs three data points before it can be initialised. However, we wait for an
                # additional point so that we can immediately integrate and add it to the true vacuum fraction and false
                # vacuum probability arrays as usual below.
                if integrator_true_vac_vol is None and len(self.action_sampler.subT) == 4:
                    integrator_true_vac_vol = CubedHelper(
                        [0, 1, 2],
                        outerFunction_trueVacVol,
                        innerFunction_trueVacVol,
                        sampleTransformationFunction,
                    )

                    # Populate volume-dependent properties for history samples 1 and 2,
                    # using subT samples since it can belong to earlier sets if T[i] .
                    for j, d in enumerate(integrator_true_vac_vol.data[1:], start=1):
                        self.update_after_vac(
                            d,
                            self.action_sampler.subT[j],
                            self.action_sampler.subT[j - 1] - self.action_sampler.subT[j],
                            j,
                        )

                    # Do the same thing for the average bubble radius integration helper. This needs to be done after Pf
                    # has been filled with data because outerFunction_avgBubRad uses this data.
                    integrator_bubble_radius = LinearHelper(
                        [0, 1],
                        outerFunction_avgBubRad,
                        innerFunction_avgBubRad,
                        outerFunction_avgBubRad,
                        sampleTransformationFunction,
                    )

                    # Since the average bubble radius integration helper requires one less data point for
                    # initialisation, it currently contains one less data point than it should have. Add one more data
                    # point: the previous temperature sample. The current temperature sample will be added later in this
                    # iteration of i.
                    integrator_bubble_radius.integrate(
                        len(self.action_sampler.subT) - 2
                    )

                    # Don't add the first element since we have already stored self.properties.vol_ext[0] = 0, Pf[0] = 1, etc.
                    for d in integrator_bubble_radius.data[1:]:
                        self.update_after_rad(d)  # history samples 1 and 2

                if integrator_true_vac_vol is not None:
                    integrator_true_vac_vol.integrate(len(self.action_sampler.subT) - 1)
                    self.update_after_vac(
                        # From the fourth history sample onwards.
                        integrator_true_vac_vol.data[-1],
                        T[i],
                        dT,
                        -1,
                    )
                    integrator_bubble_radius.integrate(
                        len(self.action_sampler.subT) - 1
                    )
                    self.update_after_rad(
                        integrator_bubble_radius.data[-1]
                    )

                # Check if we have reached any milestones (e.g. unit nucleation, percolation, etc.).

                self.check_milestones()

                if self.properties.completed and not self.analyse_past_completion:
                    break

            # ==========================================================================================================
            # End subsampling.
            # ==========================================================================================================

            if self.properties.completed and not self.analyse_past_completion:
                logger.debug("Found Tf, stopping sampling")
                break

            if sampleData.T <= self.Tmin:
                logger.debug("The transition does not complete before reaching Tmin")
                break

            # Choose the next value of S/T we're aiming to sample.
            sample_obtained, message = self.action_sampler.next_sample(
                sampleData, self.properties.gamma, self.properties.bubble_num[-1]
            )

            simIndex += 1

            if not sample_obtained and message == "Reached Tmin":
                logger.debug("Terminating transition analysis: reached Tmin")
                break

            if not sample_obtained:
                logger.debug(
                    "Terminating transition analysis after failing to get next action sample. Reason:",
                    message,
                )
                self.properties.analysed = False
                self.properties.error = f"failed at T = {sampleData.T}: {message}"
                break

        # ==============================================================================================================
        # End transition analysis.
        # ==============================================================================================================

        self.finalize_properties()

    def prime_transition_analysis(self):
        TcData = ActionSample(self.properties.T_c)

        logger.debug(
            f"Bisecting to find S/T = {self.action_sampler.maxSonTThreshold} ± {self.action_sampler.toleranceSonT}"
        )

        curve_data = self.find_nucleation_temp_window()

        # TODO: Maybe use the names from here anyway? The current set of names is a little confusing!
        data = curve_data.desired_data
        bisectMinData = curve_data.below_data
        lower_s_on_t_data = curve_data.lower_action
        allSamples = curve_data.action_samples

        # If we didn't find any action values near the nucleation threshold, we are done.
        if data is None or not data.is_valid:
            if not allSamples:
                return

            allSamples = sorted(allSamples, key=lambda t: t[0])
            self.properties.T = [sample[0] for sample in allSamples]
            self.properties.action_3d = [sample[1] for sample in allSamples]
            return

        intermediateData = data.copy()

        self.action_sampler.lower_s_on_t_data = lower_s_on_t_data

        logger.debug(
            "Attempting to find next reasonable (T, S/T) sample below maxSonTThreshold..."
        )

        if data.SonT > self.action_sampler.minSonTThreshold + 0.8 * (
            self.action_sampler.maxSonTThreshold - self.action_sampler.minSonTThreshold
        ):
            logger.debug(
                "Presumably not a subcritical transition curve, with current S/T near maxSonTThreshold."
            )
            subcritical = False
            # targetSonT is the first S/T value we would like to sample. Skipping this might lead to numerical errors in the
            # integration, and sampling at higher S/T values is numerically insignificant.
            # targetSonT = minSonTThreshold + 0.98*(min(maxSonTThreshold, data.SonT) - minSonTThreshold)
            targetSonT = data.SonT * self.action_sampler.stepSizeMax

            # Check if the bisection window can inform which temperature we should sample to reach the target S/T.
            if abs(bisectMinData.SonT - targetSonT) < 0.3 * (
                self.action_sampler.maxSonTThreshold
                - self.action_sampler.minSonTThreshold
            ):
                interpFactor = (targetSonT - bisectMinData.SonT) / (
                    data.SonT - bisectMinData.SonT
                )
                intermediateData.T = bisectMinData.T + interpFactor * (
                    data.T - bisectMinData.T
                )
            # Otherwise, check if the low S/T data can inform which temperature we should sample to reach the target S/T.
            elif len(lower_s_on_t_data) > 0 and abs(
                lower_s_on_t_data[-1].SonT - targetSonT
            ) < 0.5 * (
                self.action_sampler.maxSonTThreshold
                - self.action_sampler.minSonTThreshold
            ):
                interpFactor = (targetSonT - lower_s_on_t_data[-1].SonT) / (
                    data.SonT - lower_s_on_t_data[-1].SonT
                )
                intermediateData.T = lower_s_on_t_data[-1].T + interpFactor * (
                    data.T - lower_s_on_t_data[-1].T
                )
            # Otherwise, all that's left to do is guess.
            else:
                # Try sampling S/T at a temperature just below where S/T = maxSonTThreshold, and determine where to sample
                # next based on the result.
                intermediateData.T = self.Tmin + 0.99 * (data.T - self.Tmin)

            intermediateData.S3 = self.action_sampler.evaluate_action(
                intermediateData.T
            )

            if not intermediateData.is_valid:
                self.properties.error = f"Failed to evaluate action at trial temperature T={intermediateData.T}"
                return

            # If we happen to sample too far away from 'data' (which can happen if S/T is very steep near maxSonTThreshold),
            # then we should correct our next sample to be closer to maxSonTThreshold. In case of a noisy action, make sure
            # to limit the number of samples and simply choose the result with the closest S/T to maxSonTThreshold.
            maxCorrectionSamples = 5
            correctionSamplesTaken = 0
            closestPoint = intermediateData.copy()

            # While our sample's S/T is too far from the target value, step closer to 'data' and try again.
            while (
                correctionSamplesTaken < maxCorrectionSamples
                and abs(1 - abs(intermediateData.SonT - data.SonT) / data.SonT)
                < self.action_sampler.stepSizeMax
            ):
                logger.debug(
                    "Sample too far from target S/T value at T =",
                    intermediateData.T,
                    "with S/T =",
                    intermediateData.SonT,
                )
                logger.debug("Trying again at T =", 0.5 * (intermediateData.T + data.T))
                correctionSamplesTaken += 1
                # Step halfway across the interval and try again.
                intermediateData.T = 0.5 * (intermediateData.T + data.T)
                intermediateData.S3 = self.action_sampler.evaluate_action(
                    intermediateData.T
                )

                # Store this point so we don't have to resample near it.
                self.action_sampler.insert_lower_s_on_t_data(intermediateData.copy())

                # If this is the closest point, store this in case the next sample is worse (for a noisy action).
                if abs(intermediateData.SonT - data.SonT) < abs(
                    closestPoint.SonT - data.SonT
                ):
                    closestPoint = intermediateData.copy()

            # If we corrected intermediate data, make sure to update it to the closest point (to maxSonTThreshold) sampled.
            if correctionSamplesTaken > 0:
                closestPoint = intermediateData.copy()

            # Given that we took a small step in temperature and have a relatively large S/T, an increase in S/T means there
            # is insufficient time for nucleation to occur. It is improbable that S/T would drop to a small enough value
            # within this temperature range to yield nucleation.
            if intermediateData.SonT >= data.SonT:
                logger.debug("S/T increases before nucleation can occur.")
                return

            self.action_sampler.T.extend([data.T, intermediateData.T])
            self.action_sampler.SonT.extend([data.SonT, intermediateData.SonT])
        else:
            logger.debug(
                "Presumably a subcritical transition curve, with current S/T significantly below maxSonTThreshold."
            )
            subcritical = True

            # Take a very small step, with the size decreasing as S/T decreases.
            interpFactor = 0.99 + 0.009 * (
                1 - data.SonT / self.action_sampler.minSonTThreshold
            )
            intermediateData.T = self.Tmin + interpFactor * (data.T - self.Tmin)

            # There's no point taking a tiny temperature step if we already took a larger step away from Tmax as our highest
            # sample point.
            intermediateData.T = min(intermediateData.T, 2 * data.T - self.Tmax)
            intermediateData.S3 = self.action_sampler.evaluate_action(
                intermediateData.T
            )

            # Don't accept cases where S/T is negative (translated to 0) for the last two evaluations. This suggests the
            # bounce solver is failing and we cannot proceed reliably.
            if (
                not intermediateData.is_valid
                or intermediateData.SonT == 0
                and TcData.SonT == 0
            ):
                self.properties.error = f"Failed to evaluate action at trial temperature T={intermediateData.T}"
                # print('This was for a subcritical transition with initial S/T:', data.SonT, 'at T:', data.T)
                return

            # If we couldn't sample all the way to Tmax, predict what the action would be at Tmax and store that as a
            # previous sample to be used in the following integration. intermediateData will be used as the next sample
            # point.
            if data.T < self.Tmax:
                maxSonT = data.SonT + (data.SonT - intermediateData.SonT) * (
                    self.Tmax - data.T
                ) / (data.T - intermediateData.T)

                self.action_sampler.T.extend([self.Tmax, data.T])
                self.action_sampler.SonT.extend([maxSonT, data.SonT])

                # We have already sampled this data point and should use it as the next point in the integration. Storing it
                # in lower_s_on_t_data automatically results in this desired behaviour. No copy is required as we don't alter
                # intermediateData from this point on.
                self.action_sampler.insert_lower_s_on_t_data(intermediateData)
            # If we sampled all the way to Tmax, use the sample there and intermediateData as the samples for the following
            # integration.
            else:
                self.action_sampler.T.extend([data.T, intermediateData.T])
                self.action_sampler.SonT.extend([data.SonT, intermediateData.SonT])

            logger.debug(
                "Found next sample: T =",
                intermediateData.T,
                "and S/T =",
                intermediateData.SonT,
            )

        # Now take the same step in temperature and evaluate the action again.
        sampleData = intermediateData.copy()
        sampleData.T = 2 * intermediateData.T - data.T

        if (
            not subcritical
            and len(self.action_sampler.lower_s_on_t_data) > 0
            and self.action_sampler.lower_s_on_t_data[-1].T >= sampleData.T
        ):
            if self.action_sampler.lower_s_on_t_data[-1].T < self.action_sampler.T[-1]:
                sampleData = self.action_sampler.lower_s_on_t_data[-1].copy()
            else:
                sampleData.S3 = self.action_sampler.evaluate_action(sampleData.T)

            self.action_sampler.lower_s_on_t_data.pop()
        else:
            sampleData.S3 = self.action_sampler.evaluate_action(sampleData.T)

            if not sampleData.is_valid:
                print("Failed to evaluate action at trial temperature T=", sampleData.T)

        self.action_sampler.set_step_size(
            low=sampleData, mid=intermediateData, high=data
        )

        # We have already sampled this data point and should use it as the next point in the integration. Storing it in
        # lower_s_on_t_data automatically results in this desired behaviour. For a near-instantaneous subcritical transition,
        # this will actually be the *second* next point in the integration, as the handling of intermediateData is also
        # postponed, and should be done before sampleData.
        self.action_sampler.insert_lower_s_on_t_data(sampleData.copy())

        return sampleData

    def estimate_max_significant_s_on_t(self, tolerance=2.0):
        actionMin = 50
        actionMax = 200
        action = 160

        while actionMax - actionMin > tolerance:
            action = 0.5 * (actionMin + actionMax)

            nucRate = self.instantaneous_nucleation_rate(self.Tmax, action)
            numBubbles = nucRate * (self.Tmax - self.Tmin)

            if 0.1 < numBubbles < 10:
                return action

            if numBubbles < 1:
                actionMax = action
            else:
                actionMin = action

        return action

    def sign_label(self, data):
        if not data.is_valid:
            return "unknown"

        if (
            abs(data.SonT - self.action_sampler.maxSonTThreshold)
            <= self.action_sampler.toleranceSonT
        ):
            return "equal"

        if data.SonT > self.action_sampler.maxSonTThreshold:
            return "above"

        return "below"

    def find_nucleation_temp_window(self):
        """
        Use bisection to find the temperature at which S / T ~ maxSonTThreshold
        """
        curve_data = CurveData()
        Tstep = 0.01 * (self.Tmax - self.Tmin)
        actionSamples = []
        lowerActionData = []

        TLow = self.Tmin
        THigh = self.Tmax

        def record_action(data):
            data.S3 = self.action_sampler.evaluate_action(data.T)
            actionSamples.append((data.T, data.SonT, data.is_valid))
            if (
                data.is_valid
                and self.action_sampler.minSonTThreshold
                < data.SonT
                < self.action_sampler.maxSonTThreshold
            ):
                lowerActionData.append(data.copy())

        def save_curve_shape(success=False):
            dataToUse = data
            lowerTSampleToUse = lowerTSample

            # If the transition is said to fail (e.g. due to failure to evaluate the bounce in the thin-walled limit), check
            # if we have enough data to suggest the transition should occur.
            if not success:
                # Find the highest temperature for which the action is below the nucleation threshold.
                maxTempBelowIndex = -1
                prevMaxTempBelowIndex = -1
                for i in range(len(actionSamples)):
                    if (
                        actionSamples[i][2]
                        and actionSamples[i][1] < self.action_sampler.maxSonTThreshold
                    ):
                        if (
                            maxTempBelowIndex < 0
                            or actionSamples[i][0] > actionSamples[maxTempBelowIndex][0]
                        ):
                            prevMaxTempBelowIndex = maxTempBelowIndex
                            maxTempBelowIndex = i

                # If such a sample exists, we can use this as the desired data point.
                if maxTempBelowIndex > -1:
                    success = True
                    temp = actionSamples[maxTempBelowIndex][0]
                    action = actionSamples[maxTempBelowIndex][1]
                    dataToUse = ActionSample(temp, action * temp)
                    if not dataToUse.is_valid:
                        logger.warning(
                            "Replacement ActionSample is not valid: T=%s S3=%s",
                            dataToUse.T,
                            dataToUse.S3,
                        )

                    # Attempt to also store the sample point directly before this in temperature.
                    if prevMaxTempBelowIndex > -1:
                        temp = actionSamples[prevMaxTempBelowIndex][0]
                        action = actionSamples[prevMaxTempBelowIndex][1]
                        lowerTSampleToUse = ActionSample(temp, action * temp)
                        if not lowerTSampleToUse.is_valid:
                            logger.warning(
                                "Replacement ActionSample is not valid: T=%s S3=%s",
                                lowerTSampleToUse.T,
                                lowerTSampleToUse.S3,
                            )
                    else:
                        lowerTSampleToUse = None

            if success:
                curve_data.set_desired_data(dataToUse)
                curve_data.set_below_data(lowerTSampleToUse)
                # We probably just stored data in lowerActionData, so remove it since we're using it as the target value.
                if (
                    self.action_sampler.minSonTThreshold
                    < dataToUse.SonT
                    < self.action_sampler.maxSonTThreshold
                ):
                    lowerActionData.pop()
            curve_data.append_action_samples(actionSamples)
            curve_data.append_lower_action(lowerActionData)

        # Evaluate the action at Tmin. (Actually just above so we avoid issues where the phase might disappear.)
        data = ActionSample(self.Tmin + Tstep)
        record_action(data)
        labelLow = self.sign_label(data)

        # TODO: the assumption is that if the action calculation fails, it's probably because the barrier becomes too small,
        #  hence the action would be very low.
        if labelLow == "unknown":
            if self.allow_errors_tn:
                labelLow = "below"
            # else we would have returned already.

        # If the action is high at Tmin.
        if labelLow in ("above", "equal"):
            # Check at a slightly higher temperature to determine whether the action is increasing or decreasing.

            # Store the result at Tmin to compare to.
            minT = data.T
            minAction = data.SonT
            minLabel = labelLow

            lowerTSample = data.copy()
            data.T += Tstep
            record_action(data)

            if data.is_valid:
                labelLow = self.sign_label(data)
                TLow = data.T

                # If the action is increasing (going from Tmin to Tmin+deltaT), then we will not find a lower action.
                if data.SonT > minAction:
                    # If the action at the minimum temperature was equal to the threshold within tolerance, we have shown
                    # that it was the minimum action overall and can return it as the only solution.
                    if minLabel == "equal":
                        data.T = minT
                        curve_data.set_desired_data(data)

                    save_curve_shape()
                    return curve_data

        # Evaluate the action at Tmax if this transition is not evaluated at the critical temperature. Otherwise we already
        # know the action is divergent at the critical temperature.
        if self.properties.T_c and (
            self.Tmax < self.properties.T_c or self.properties.subcritical
        ):
            if self.Tmax < self.properties.T_c:
                data.T = self.Tmax
            else:
                data.T = self.Tmin + 0.98 * (self.Tmax - self.Tmin)

            record_action(data)

            labelHigh = self.sign_label(data)

            seenBelowAtTHigh = labelHigh == "below"

            # If the action at the high temperature is too low, sample closer to Tmax.
            while labelHigh == "below" and abs(self.Tmax - data.T) / self.Tmax > 1e-4:
                lowerTSample = data.copy()
                data.T = 0.5 * (data.T + self.Tmax)
                Tstep = 0.1 * (self.Tmax - data.T)
                record_action(data)

                # TODO: cleanup if this still works [2023]
                # calculateActionSimple(potential, data, fromPhase, toPhase, Tstep=-Tstep, bDebug=settings.bDebug)
                # actionSamples.append((data.T, data.SonT, data.is_valid))
                labelLow = "below"
                labelHigh = self.sign_label(data)

            if labelHigh == "unknown":
                if self.allow_errors_tn:
                    # If we have sampled the action close to Tmax and saw it was below the target value, claim that the
                    # failed action sample even closer to Tmax would also be below. If we have not seen the action below
                    # the target value close to Tmax, claim that the action is instead above the target value.
                    labelHigh = "below" if seenBelowAtTHigh else "above"
                # else we would have returned already.

            if labelHigh == "below":
                save_curve_shape(True)
                return curve_data
        else:
            labelHigh = "above"

        labelMid = "unknown"
        TMid = 0.5 * (TLow + THigh)

        # If both endpoints of the sample region are above the target value, bisect until we have one endpoint below the
        # target value.
        while labelLow == "above" and labelHigh == "above":
            lowerTSample = data.copy()
            data.T = TMid
            record_action(data)

            Tstep *= 0.5
            labelMid = self.sign_label(data)

            if labelMid == "unknown":
                if self.allow_errors_tn:
                    labelMid = "below"
                # else we would have returned already.

            if labelMid in ("below", "equal"):
                TLow = TMid
                labelLow = labelMid
                break

            # If the midpoint is also above the target value, we need to determine whether the action is increasing or
            # decreasing here. This determines which half of the region the target value could lie within, as we are
            # seeking regions of lower action.

            # The temperature stored in data might be slightly different that TMid if there was a failed action calculation
            # and a later attempt was successful.
            midT = data.T
            midSonT = data.SonT
            lowerTSample = data.copy()
            data.T += Tstep
            record_action(data)

            if not data.is_valid:
                if self.allow_errors_tn:
                    TLow = TMid
                # else we would have returned already.
            elif data.SonT > midSonT:
                THigh = TMid
            else:
                TLow = TMid

            # If the temperature window is becoming too small, claim that the target value cannot be found. The below
            # extrapolation step should make this unnecessary. TODO: [2023] why are we still doing it then?
            if (THigh - TLow) / (self.Tmax - self.Tmin) < 0.01:
                logger.debug(
                    "Unable to find action below desired value before temperature window reduced to",
                    THigh - TLow,
                    "GeV.",
                )

                save_curve_shape()
                return curve_data

            # Given the gradient of the action we have approximated, predict the temperature at which the target value
            # would be reached based on linear extrapolation. Since the gradient will overestimate the rate at which the
            # target value is reached (based on the possible shape of the action curve), if this predicted temperature lies
            # outside of the current temperature window, we can conservatively claim that the target value cannot be found.
            dTdS = (data.T - midT) / (data.SonT - midSonT)

            if data.SonT > midSonT:
                TPredicted = (
                    midT - (midSonT - self.action_sampler.maxSonTThreshold) * dTdS
                )
                extrapolation_failed = TPredicted < TLow
            else:
                TPredicted = (
                    data.T - (data.SonT - self.action_sampler.maxSonTThreshold) * dTdS
                )
                extrapolation_failed = TPredicted > THigh

            if extrapolation_failed:
                logger.debug(
                    "S/T will not go below",
                    self.action_sampler.maxSonTThreshold,
                    "based on linear extrapolation.",
                )

                save_curve_shape()
                return curve_data

            TMid = 0.5 * (TLow + THigh)

        # Now we should have labelLow='below' and labelHigh='above'. That is, we bracket the desired solution. We can simply
        # bisect from here.
        while THigh - TLow > (self.Tmax - self.Tmin) * 1e-5:
            lowerTSample = data.copy()
            TMid = 0.5 * (TLow + THigh)
            data.T = TMid
            # Negative because thin-walled errors for T ~ Tc are more likely.
            Tstep = -0.05 * (THigh - TLow)
            record_action(data)

            prevLabelMid = labelMid
            labelMid = self.sign_label(data)

            if labelMid == "unknown":
                if self.allow_errors_tn:
                    if prevLabelMid in ("below", "unknown"):
                        THigh = TMid
                    else:
                        TLow = TMid
                # else we would have returned already.
            elif labelMid == "equal":
                save_curve_shape(True)
                return curve_data
            elif labelMid == "above":
                THigh = TMid
            else:
                TLow = TMid

        save_curve_shape(True)
        return curve_data

    def gamma_rate(
        self, T: Union[float, np.ndarray], action: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        return T**4 * (action / (2 * np.pi)) ** (3 / 2) * np.exp(-action)

    def instantaneous_nucleation_rate(self, T: float, action: float) -> float:
        return self.gamma_rate(T, action) / (T * self.hubble_squared(T) ** 2)

    def hubble_squared(self, T: float) -> float:
        energy_density = hydrodynamics.cosmological_energy_density(
            self.fromPhase,
            self.toPhase,
            self.potential,
            T,
            self.ground_state_energy_density,
        )
        return hubble_squared_from_energy_density(energy_density)

    def get_hydro_vars(self, T: float) -> HydroVars:
        return hydrodynamics.make_hydro_vars(
            self.fromPhase,
            self.toPhase,
            self.potential,
            T,
            self.ground_state_energy_density,
        )

    def reheat_temperature(self, T: float) -> float:
        return hydrodynamics.reheat_temperature(
            self.fromPhase,
            self.toPhase,
            self.potential,
            T,
            self.properties.T_c,
            self.Tmin,
        )

    def could_complete(self, maxAction: float) -> bool:
        if self.action_sampler.T[-1] <= self.potential.minimum_temperature:
            return False

        # If the nucleation rate is still high.
        if self.action_sampler.SonT[-1] < maxAction:
            return True

        # Check if the transition progress is speeding up (i.e. the rate of change of Pf is increasing).
        if (
            self.properties.Pf[-2] - self.properties.Pf[-1]
            > self.properties.Pf[-3] - self.properties.Pf[-2]
        ):
            return True

        # If the transition has stagnated (or hasn't even begun).
        if self.properties.Pf[-1] == self.properties.Pf[-2]:
            return False

        # Assume the transition progress (i.e. change in Pf) is linear from here. Extrapolate to Tmin. Predict what
        # temperature would yield P(T) = 0.
        T0 = self.action_sampler.subT[-1] - self.properties.Pf[-1] * (
            self.action_sampler.subT[-2] - self.action_sampler.subT[-1]
        ) / (self.properties.Pf[-2] - self.properties.Pf[-1])

        # If this temperature is above the minimum temperature for which this transition can still occur, then it's possible
        # that it could complete.
        return T0 >= self.Tmin


def hubble_squared(
    fromPhase: Phase,
    toPhase: Phase,
    potential,
    T: float,
    ground_state_energy_density: float | None,
) -> float:
    energy_density = hydrodynamics.cosmological_energy_density(
        fromPhase,
        toPhase,
        potential,
        T,
        ground_state_energy_density,
    )
    return hubble_squared_from_energy_density(energy_density)
