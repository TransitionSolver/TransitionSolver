"""
Efficiency formula
==================

Based on https://arxiv.org/abs/2004.06995
"""

import warnings

import numpy as np
from scipy.integrate import solve_ivp, quad


def mu(xi, v):
    """
    @returns Eq. 16 for boosted fluid velocity
    """
    return (xi - v) / (1. - xi * v)


def gamma(v):
    """
    @returns Lorentz factor below eq. 5
    """
    return (1. - v**2)**-0.5


def kappa_nu_model(cs2, al, vp, use_cj=True, rv1=1e-10):
    r"""
    Based on code from Appendix A of https://arxiv.org/abs/2004.06995

    Boundary for velocity $v_1$ close to zero, but not quite at zero to avoid division by zero

    @param cs2  $c_s^2$, the speed of sound squared
    @param al $\alpha_\bar\theta$, the strength of PT
    @param vp $v_p \equiv \xi_w$, the bubble wall velocity
    @param rv1 Velocity boundary value relative to $v_0$

    @returns $\kappa_{\bar\theta}$, the efficiency
    """
    nu = 1. / cs2 + 1.

    if not use_cj:
        # eq. 52
        c = 1. - 3. * al + vp**2 * (1. / cs2 + 3. * al)
        # eq. 53
        d = c**2 - 4 * vp**2 / cs2

        if d < 0:
            raise RuntimeError("vp too small for detonation")

        # eq. 51 for fluid velocity behind wall
        vm = cs2 * (c + np.sqrt(d)) / (2 * vp)
    else:
        # analytic result in if using Chapman-Jouget velocity
        vm = np.sqrt(cs2)

    def dxi_dv(v, xi):
        r"""
        @returns Eq. 14
        """
        return 0.5 * gamma(v)**2 * (1. - v * xi) * (mu(xi, v)**2 / cs2 - 1.) * xi / v

    def dw_dv(v, xi, w):
        r"""
        @returns Eq. 15
        """
        return nu * gamma(v)**2 * mu(xi, v) * w

    def dxi_w_dv(v, xi_w):
        r"""
        @returns Eq. 14 and 15
        """
        xi, w = xi_w
        return [dxi_dv(v, xi), dw_dv(v, xi, w)]

    # eq. 54 for enthalpy
    wm = (vp / vm) * (1. / cs2 + 3. * al) - 1. + 3. * al
    wp = 1. / cs2 - vp / vm

    # boundary condition for \xi
    xi0 = vp
    # boundary condition for w
    w0 = wm
    # boundaries for v
    v0 = mu(vp, vm)
    v1 = rv1 * v0
    # solve system of differential equations for \xi and w
    sol = solve_ivp(dxi_w_dv, [v0, v1], [xi0, w0], method="RK45", rtol=1e-7, atol=1e-10,
                    vectorized=True, dense_output=True)
    if not sol.success:
        warnings.warn(
            f"ODE integration for kappa_nu_model failed: {sol.message} "
            f"(cs2={cs2}, alpha={al}, vp={vp}, use_cj={use_cj}). "
            "The returned efficiency may be unreliable.",
            RuntimeWarning,
            stacklevel=2,
        )

    def rho_fl_integrand(v):
        """
        Note that integrating wrt v hence dxidv factor

        @returns Eq. 5 integrand
        """
        xi, w = sol.sol(v)
        return dxi_dv(v, xi) * xi**2 * v**2 * gamma(v)**2 * w

    # eq. 5
    rho_fl = 3. / vp**3 * quad(rho_fl_integrand, v1, v0)[0]

    # eq. 34
    D_theta = 3. * al * wp

    # eq. 36 for kappa
    return 4 * rho_fl / D_theta


# BEGIN restored nu-mu model (4d7fe68, parent of 1ddaa7d)
# Giese et al., arXiv:2010.09744, Appendix B.


def getwow(a, b):
    return a * gamma(a)**2 / (b * gamma(b)**2)


def getvm(al, vw, cs2b):
    cb = np.sqrt(cs2b)
    if vw < cb:
        return (vw, 0)

    cc = 1 + vw**2 / cs2b - 3 * al * (1 - vw**2)
    cc_cj = 2 * vw / cb
    delta = cc - cc_cj
    # The CJ detonation has a sonic downstream flow and a double root.
    if abs(delta) <= 4 * np.finfo(float).eps * cc_cj:
        return (cb, 2)
    if delta < 0:
        return (cb, 1)

    disc = delta * (cc + cc_cj)
    return ((cc + np.sqrt(disc)) * cs2b / (2 * vw), 2)


def dfdv(xiw, v, cs2):
    xi, w = xiw
    relative_v = mu(xi, v)
    gamma_sq = gamma(v)**2
    dxidv = 0.5 * gamma_sq * (1 - v * xi) * (relative_v**2 / cs2 - 1) * xi / v
    dwdv = (1 + 1 / cs2) * gamma_sq * relative_v * w
    return [dxidv, dwdv]


def getKandWow(vw, v0, cs2):
    if v0 == 0:
        return 0.0, 1.0

    # Old shock criterion: mu(vw, v0) * vw <= cs2. Compare in the bubble frame
    # to avoid a round trip through mu at the upper shooting bound.
    v0_shock = mu(vw, cs2 / vw)
    shock = v0 >= v0_shock

    def shock_front(v, xi_w):
        xi = xi_w[0]
        return xi * mu(xi, v) - cs2

    shock_front.terminal = True
    if shock and shock_front(v0, (vw, 1.0)) >= 0:
        # At the upper shooting bound, the shock coincides with the wall.
        return 0.0, getwow(vw, mu(vw, v0))

    # Match PR #27: tighter RK45 tolerances and a relative cutoff before v=0.
    sol = solve_ivp(
        lambda v, xiw: dfdv(xiw, v, cs2), [v0, 1e-10 * v0], [vw, 1.0],
        method="RK45", rtol=1e-7, atol=1e-10, dense_output=True,
        events=shock_front if shock else None,
    )
    if not sol.success:
        warnings.warn(
            f"ODE integration for kappaNuMuModel failed: {sol.message} "
            f"(cs2={cs2}, vw={vw}, v0={v0}, shock={shock}). "
            "The returned efficiency may be unreliable.",
            RuntimeWarning,
            stacklevel=2,
        )

    v1 = sol.t[-1]

    def integrand(v):
        xi, w = sol.sol(v)
        dxidv = dfdv((xi, w), v, cs2)[0]
        return w * (xi * v)**2 * gamma(v)**2 * dxidv

    # As in the detonation solver, integrate over v using dxi/dv.
    Kint = 4 / vw**3 * quad(integrand, v0, v1)[0]
    if shock:
        # Normalize the upstream profile to the enthalpy ahead of the shock.
        # If the shock is unresolved at the cutoff, use the last point as in the old code.
        xi1, w1 = sol.y[:, -1]
        wow = getwow(xi1, mu(xi1, v1)) / w1
        return Kint * wow, wow

    return Kint, 1.0


def alN(al, wow, cs2b, cs2s):
    da = (1 / cs2b - 1 / cs2s) / (3 * (1 / cs2s + 1))
    return (al + da) * wow - da


def getalNwow(vp, vm, vw, cs2b, cs2s):
    _, wow = getKandWow(vw, mu(vw, vp), cs2s)
    al = (vp / vm - 1) * (vp * vm / cs2b - 1) / (3 * (1 - vp**2))
    return (alN(al, wow, cs2b, cs2s), wow)


def kappaNuMuModel(cs2b, cs2s, al, vw, use_cj=False):
    """Return the efficiency for a deflagration, hybrid, or detonation.

    cs2b and cs2s are squared sound speeds in the broken and symmetric
    phases, and al is the far-field pseudotrace strength.
    Set use_cj=True when vw is the CJ speed for these inputs.
    """
    if not (0 < cs2b < 1 and 0 < cs2s < 1 and 0 < vw < 1
            and np.isfinite(al) and al > 0):
        raise ValueError("The nu-mu model requires subluminal speeds and finite positive alpha")

    if use_cj:
        # At the CJ double root, roundoff can make the discriminant negative.
        vm, mode = np.sqrt(cs2b), 2
    else:
        vm, mode = getvm(al, vw, cs2b)

    if mode < 2:
        almax, _ = getalNwow(0, vm, vw, cs2b, cs2s)
        if almax < al:
            raise RuntimeError("alpha too large for shock")
        vp = min(cs2s / vw, vw)
        almin, _ = getalNwow(vp, vm, vw, cs2b, cs2s)
        if almin > al:
            raise RuntimeError("alpha too small for shock")

        iv = [[vp, almin], [0, almax]]
        while abs(iv[1][0] - iv[0][0]) > 1e-7:
            vpm = (iv[1][0] + iv[0][0]) / 2
            alm = getalNwow(vpm, vm, vw, cs2b, cs2s)[0]
            if alm > al:
                iv = [iv[0], [vpm, alm]]
            else:
                iv = [[vpm, alm], iv[1]]
        vp = (iv[1][0] + iv[0][0]) / 2
        Ksh, wow = getKandWow(vw, mu(vw, vp), cs2s)
    else:
        # In a detonation the fluid ahead of the wall is at rest in the bubble frame.
        Ksh, wow, vp = 0, 1, vw

    if mode > 0:
        Krf, _ = getKandWow(vw, mu(vw, vm), cs2b)
        Krf *= -wow * getwow(vp, vm)
    else:
        Krf = 0

    return (Ksh + Krf) / al
# END restored nu-mu model
