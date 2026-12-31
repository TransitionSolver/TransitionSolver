"""
Compute action by CosmoTransitions or PhaseTracer
=================================================
"""

import os
import sys
import warnings
from contextlib import redirect_stdout

import numpy as np

from . import eigen
from .cppyy_compat import import_cppyy
from .phasetracer import PT_LIB, PT_INCLUDE, EP_INCLUDE


cppyy = import_cppyy()
cppyy.cache_load_library(str(PT_LIB))
cppyy.cache_add_include_path(str(EP_INCLUDE))
cppyy.cache_add_include_path(str(PT_INCLUDE))
cppyy.cache_include(str(PT_INCLUDE / "action_calculator.hpp"))
cppyy.cache_cppdef("LOGGER(error)")

from cppyy.gbl import PhaseTracer 


def action_ct(potential, T, false_vacuum, true_vacuum, verbose=False, **kwargs):
    """
    @returns Action from CosmoTransitions's path deformation algorithm
    """
    try:
        from cosmoTransitions import pathDeformation
    except ModuleNotFoundError as exc:
        if exc.name != "cosmoTransitions":
            raise
        raise ImportError(
            "CT action requires CosmoTransitions. Install it with pip install cosmoTransitions."
        ) from exc

    true_flat = np.asarray(true_vacuum, dtype=float).reshape(-1)
    false_flat = np.asarray(false_vacuum, dtype=float).reshape(-1)
    path_points = np.vstack([true_flat, false_flat])

    def V_ct(X):
        return potential(X, T)

    def dV_ct(X):
        X_arr = np.asarray(X, dtype=float)
        g = np.asarray(potential.grad(X_arr, T), dtype=float)
        return g.reshape(X_arr.shape)

    with (
        open(os.devnull, "w") as devnull,
        redirect_stdout(sys.stdout if verbose else devnull),
    ):
        return pathDeformation.fullTunneling(
            path_points, V_ct, dV_ct, verbose=verbose, **kwargs
        ).action


def action_pt(potential, T, false_vacuum, true_vacuum, **kwargs):
    """
    @returns Action from PhaseTracer's path deformation algorithm
    """
    action_calculator = PhaseTracer.ActionCalculator(potential)
    action_calculator.__python_owns__ = False

    if "maxiter" in kwargs:
        action_calculator.set_PD_path_maxiter(kwargs["maxiter"])

    if "V_spline_samples" in kwargs:
        action_calculator.set_PD_V_spline_samples(kwargs["V_spline_samples"])

    tunneling_params = kwargs.get("tunneling_findProfile_params", {})

    if "xtol" in tunneling_params:
        action_calculator.set_PD_xtol(tunneling_params["xtol"])

    if "phitol" in tunneling_params:
        action_calculator.set_PD_phitol(tunneling_params["phitol"])

    action = action_calculator.get_action(
        eigen.vector(true_vacuum), eigen.vector(false_vacuum), T
    )

    if np.isnan(action) or action < 0:
        warnings.warn(f"Failed to compute action at T = {T}. action = {action}")
        return None

    return action
