"""The analytical bed displacement under a disc of ice, Bueler, Lingle & Brown (2007): an elastic plate
of flexural rigidity D over a viscous half-space of viscosity η and density ρ_m, loaded at t = 0 by
H_0 of ice on a disc of radius R_0,

    u(r, t) = ρ_i g H_0 R_0 ∫_0^∞ [exp(-β t / (2 η κ)) - 1] J_1(κ R_0) J_0(κ r) / β dκ,    β = ρ_m g + D κ⁴,

and its equilibrium u(r, ∞). The integral is split at `pts`, the wavenumbers where the integrand's
oscillations change scale (10^-3 down to 10^-10 m^-1 in steps of 10^0.05, then 10^-14)."""

import numpy as np
from scipy.integrate import quad
from scipy.special import j0, j1

SECONDS_PER_YEAR = 3.1556926e7
PTS = np.concatenate([10 ** np.arange(-3, -10.05, -0.05), [1e-14]])


def viscdisc_infinite(H_0, R_0, r, g, ρ_i, ρ_m, D, pts=PTS, **kwargs):
    ρg = ρ_m * g

    def equilgrand(κ, r_k):
        return j1(κ * R_0) * j0(κ * r_k) / (ρg + D * κ**4)

    u = np.zeros(len(r))
    for k in range(len(r)):
        r_k = r[k]
        result = quad(equilgrand, pts[0], 100.0 * pts[0], args=(r_k,))[0]
        for j in range(len(pts) - 1):
            result += quad(equilgrand, pts[j + 1], pts[j], args=(r_k,))[0]
        u[k] = -ρ_i * g * H_0 * R_0 * result

    return u


def viscdisc_finite(H_0, R_0, r, t_yrs, g, ρ_i, ρ_m, η, D, pts=PTS, **kwargs):
    ρg = ρ_m * g
    t = t_yrs * SECONDS_PER_YEAR

    def integrand(κ, r_k):
        β = ρg + D * κ**4
        Δ = np.exp(-β * t / (2 * η * κ)) - 1.0
        return Δ * j1(κ * R_0) * j0(κ * r_k) / β

    u = np.zeros(len(r))
    for k in range(len(r)):
        r_k = r[k]
        result = quad(integrand, pts[0], 100.0 * pts[0], args=(r_k,))[0]
        for j in range(len(pts) - 1):
            result += quad(integrand, pts[j + 1], pts[j], args=(r_k,))[0]
        u[k] = ρ_i * g * H_0 * R_0 * result

    return u
