"""
Implementation of numerical derivatives
=======================================
"""

import warnings
import numpy as np


def approx_zero(x):
    return np.abs(x) <= np.finfo(float).tiny


def derivatives(f, x, dx, order_4=True, one_sided=False):
    """
    @returns Function and first and second derivatives

    With one_sided=True, a positive dx uses forward differences and a
    negative dx uses backward differences.
    """
    f0 = f(x)
    f1 = f(x + dx)
    dx2 = dx * dx

    if approx_zero(dx) or approx_zero(dx2):
        warnings.warn("Stepsize was zero or subnormal; check for underflow")

    if one_sided:
        # Subtract f(x) before forming the finite differences.
        d1 = f1 - f0
        d2 = f(x + 2 * dx) - f0
        d3 = f(x + 3 * dx) - f0
        if order_4:
            d4 = f(x + 4 * dx) - f0
            d5 = f(x + 5 * dx) - f0
            dfdx = (48 * d1 - 36 * d2 + 16 * d3 - 3 * d4) / (12 * dx)
            d2fdx2 = (-154 * d1 + 214 * d2 - 156 * d3 + 61 * d4 - 10 * d5) / (12 * dx2)
        else:
            dfdx = (4 * d1 - d2) / (2 * dx)
            d2fdx2 = (-5 * d1 + 4 * d2 - d3) / dx2
        if approx_zero(dfdx) or approx_zero(d2fdx2):
            warnings.warn("Derivatives were zero or subnormal; check for underflow")
        return f0, dfdx, d2fdx2

    fm1 = f(x - dx)
    if not order_4:
        dfdx = (f1 - fm1) / (2 * dx)
        d2fdx2 = (f1 - 2 * f0 + fm1) / dx2
        if approx_zero(dfdx) or approx_zero(d2fdx2):
            warnings.warn("Derivatives were zero or subnormal; check for underflow")
        return f0, dfdx, d2fdx2

    f2 = f(x + 2 * dx)
    fm2 = f(x - 2 * dx)

    dfdx = (-f2 + 8 * f1 - 8 * fm1 + fm2) / (12 * dx)
    d2fdx2 = (-f2 + 16 * f1 - 30 * f0 + 16 * fm1 - fm2) / (12 * dx2)

    if approx_zero(dfdx) or approx_zero(d2fdx2):
        warnings.warn("Derivatives were zero or subnormal; check for underflow")

    return f0, dfdx, d2fdx2
