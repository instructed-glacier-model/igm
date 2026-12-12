"""Manufactured solution for LV-ELVA, the explicit laterally variable step of FastIsostasy, without IGM
(the CPU is enough).

The PDE 2 η |∇| ∂u/∂t = σ - ρ_m g u + L_D u is linear in u even with laterally variable lithosphere
thickness and viscosity, so a chosen u_m fixes the load that produces it: σ_m = 2 η |∇| ∂u_m/∂t
+ ρ_m g u_m - L_D u_m. Fed as the ice thickness, -σ_m / (ρ_i g), the step must return u_m. Here

    u_m = A(t) φ,    φ = exp(-r² / 2 s²), s = 400 km,

on the 6000 km domain with T from 150 km down to 50 km and η from 1e21 down to 1e20 Pa s towards
the centre, Gaussian with σ = 750 km, as the paper's cases a and c. Everything needed is in closed
form: the plate operator L_D φ = ∂²M_xx/∂x² + 2 ∂²M_xy/∂x∂y + ∂²M_yy/∂y² from the derivatives of the
Gaussians (test_closed_forms checks it against finite differences on a 2 km grid), and |∇| φ =
√(2π) / (2 s) · ₁F₁(3/2; 1; -r² / 2 s²) (checked against the Hankel integral s² ∫ κ² e^{-κ² s² / 2}
J_0(κ r) dκ). The source is truncated at the domain edge, where |∇| φ has decayed to 1e-4 of its
peak (it falls as r⁻³), which sets the floor of about 5e-4 of max φ on all grids.

test_steady_state: A = 1, run to equilibrium; u = φ within 2e-3 on 64 and 128 cells, which checks
the plate operator with variable D, the ρ_m g term, the signs and the units, independently of η.
test_transient: A = 1 - e^{-t / 5 kyr} to 10 kyr with variable η; u = u_m within 2e-3 for Euler
at 8 and 4 yr steps and RK4 at 8 yr, and the two Euler runs differ by less than 5e-4 (the load is
held over each step, so both time steppings are first order in a time-varying load; the temporal error
is far below the spatial floor). 2026-12-08: 2e-4 to 5e-4 on 64 to 256 cells, Euler and RK4 alike.

    pytest tests/test_manufactured.py      or      python tests/test_manufactured.py   (prints them)
"""

import os
import sys
from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from scipy.integrate import quad
from scipy.special import hyp1f1, j0

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_viscous as tv  # noqa: E402
from igm.processes.isostasy.isostasy import get_bed_displacements, get_isostasy  # noqa: E402


@dataclass(frozen=True)
class Manufactured:
    width: float = 6000e3
    s: float = 400e3  # of the bump φ
    sigma: float = 750e3  # of the lithosphere and viscosity anomalies
    T_background: float = 150e3
    T_centre: float = 50e3
    eta_background: float = 1e21
    eta_centre: float = 1e20
    tau: float = 5e3  # yr, of A(t) = 1 - exp(-t / tau)
    tolerance: float = 2e-3


MMS = Manufactured()
YEAR = 3.1556926e7


def gaussian_derivatives(x, y, s):
    """φ = exp(-(x² + y²) / 2 s²) and the derivatives the plate operator needs, keyed by their indices."""
    φ = np.exp(-(x**2 + y**2) / (2 * s**2))
    return {"": φ,
            "xx": (x**2 / s**4 - 1 / s**2) * φ, "yy": (y**2 / s**4 - 1 / s**2) * φ, "xy": x * y / s**4 * φ,
            "xxx": (-x**3 / s**6 + 3 * x / s**4) * φ, "yyy": (-y**3 / s**6 + 3 * y / s**4) * φ,
            "xxy": (y / s**4 - x**2 * y / s**6) * φ, "xyy": (x / s**4 - x * y**2 / s**6) * φ,
            "xxxx": (x**4 / s**8 - 6 * x**2 / s**6 + 3 / s**4) * φ,
            "yyyy": (y**4 / s**8 - 6 * y**2 / s**6 + 3 / s**4) * φ,
            "xxyy": (x**2 / s**4 - 1 / s**2) * (y**2 / s**4 - 1 / s**2) * φ,
            "xxxy": (x**3 * y / s**8 - 3 * x * y / s**6) * φ, "xyyy": (x * y**3 / s**8 - 3 * x * y / s**6) * φ}


def rigidity_derivatives(x, y, cfg):
    """D = c T³ with T = T_background + (T_centre - T_background) G, G the Gaussian of width σ: D, its
    first and second derivatives (keyed by their indices), and T. cfg is the method's block."""
    ν, E = cfg.flexural_rigidity.poisson_ratio, cfg.flexural_rigidity.youngs_modulus
    c, σ, ΔT = E / (12 * (1 - ν**2)), MMS.sigma, MMS.T_centre - MMS.T_background
    G = np.exp(-(x**2 + y**2) / (2 * σ**2))
    T = MMS.T_background + ΔT * G
    T_x, T_y = ΔT * (-x / σ**2) * G, ΔT * (-y / σ**2) * G
    T_xx, T_yy = ΔT * (x**2 / σ**4 - 1 / σ**2) * G, ΔT * (y**2 / σ**4 - 1 / σ**2) * G
    T_xy = ΔT * x * y / σ**4 * G
    D = {"": c * T**3, "x": 3 * c * T**2 * T_x, "y": 3 * c * T**2 * T_y,
         "xx": 3 * c * (2 * T * T_x**2 + T**2 * T_xx), "yy": 3 * c * (2 * T * T_y**2 + T**2 * T_yy),
         "xy": 3 * c * (2 * T * T_x * T_y + T**2 * T_xy)}
    return D, T


def plate_operator(φ, D, ν):
    """L_D φ = ∂²M_xx/∂x² + 2 ∂²M_xy/∂x∂y + ∂²M_yy/∂y², M_xx = -D (φ_xx + ν φ_yy), M_yy = -D (φ_yy + ν φ_xx),
    M_xy = -D (1 - ν) φ_xy, by the product rule on the dicts of derivatives."""
    P, P_x, P_xx = φ["xx"] + ν * φ["yy"], φ["xxx"] + ν * φ["xyy"], φ["xxxx"] + ν * φ["xxyy"]
    Q, Q_y, Q_yy = φ["yy"] + ν * φ["xx"], φ["yyy"] + ν * φ["xxy"], φ["yyyy"] + ν * φ["xxyy"]
    M_xx_xx = -(D["xx"] * P + 2 * D["x"] * P_x + D[""] * P_xx)
    M_yy_yy = -(D["yy"] * Q + 2 * D["y"] * Q_y + D[""] * Q_yy)
    M_xy_xy = -(1 - ν) * (D["xy"] * φ["xy"] + D["x"] * φ["xyy"] + D["y"] * φ["xxy"] + D[""] * φ["xxyy"])
    return M_xx_xx + 2 * M_xy_xy + M_yy_yy


def half_gradient_gaussian(r, s):
    """|∇| φ of the Gaussian bump: √(2π) / (2 s) ₁F₁(3/2; 1; -r² / 2 s²)."""
    return np.sqrt(2 * np.pi) / (2 * s) * hyp1f1(1.5, 1.0, -r**2 / (2 * s**2))


def viscosity(x, y):
    G = np.exp(-(x**2 + y**2) / (2 * MMS.sigma**2))
    return MMS.eta_background * (MMS.eta_centre / MMS.eta_background) ** G


def fields(n, cfg):
    """dx, φ, L_D φ, |∇| φ, T and η on the n x n grid over the domain, the bump centred on node n // 2;
    cfg is the method's block."""
    dx = MMS.width / (n - 1)
    X, Y = np.meshgrid((np.arange(n) - n // 2) * dx, (np.arange(n) - n // 2) * dx)
    D, T = rigidity_derivatives(X, Y, cfg)
    φ = gaussian_derivatives(X, Y, MMS.s)
    return dx, φ[""], plate_operator(φ, D, cfg.flexural_rigidity.poisson_ratio), \
        half_gradient_gaussian(np.hypot(X, Y), MMS.s), T, viscosity(X, Y)


def run(n, dt, t_end, A, dA_dt, time_stepping="euler", uniform_viscosity=False):
    """u after t_end years of dt steps under the manufactured load of u_m = A(t) φ (dA_dt in 1/s),
    and u_m at t_end. The elastic displacement does not enter (lithosphere density 0)."""
    cfg = tv.config("LV-ELVA")
    block = tv.params(cfg)
    block.time_stepping = time_stepping
    dx, φ, Lφ, half_grad_φ, T, η = fields(n, block)
    if uniform_viscosity:
        η = np.full_like(η, MMS.eta_background)
    isostasy_dict = get_isostasy(cfg, n, n, dx, lithosphere_thickness=tf.constant(T, tf.float32),
                       viscosity=tf.constant(η, tf.float32))
    g, ρ_m, ρ_i = cfg.gravity, block.mantle.density, cfg.ice_density
    static = ρ_m * g * φ - Lφ
    u, t = tf.zeros((n, n), tf.float32), 0.0
    for _ in range(int(round(t_end / dt))):
        σ = 2 * η * dA_dt(t) * half_grad_φ + A(t) * static
        u, _ = get_bed_displacements(isostasy_dict, tf.constant(-σ / (g * ρ_i), tf.float32), u, tf.constant(dt, tf.float32))
        t += dt
    return u.numpy(), A(t) * φ


def transient():
    """A(t) = 1 - exp(-t / τ) and dA/dt in 1/s, t in years."""
    A = lambda t: 1 - np.exp(-t / MMS.tau)  # noqa: E731
    dA_dt = lambda t: np.exp(-t / MMS.tau) / (MMS.tau * YEAR)  # noqa: E731
    return A, dA_dt


def test_closed_forms():
    """|∇| φ against the Hankel integral; L_D φ against finite differences of the moments on a 2 km grid."""
    s = MMS.s
    for r in (0.0, 200e3, 600e3, 1500e3):
        direct = s**2 * quad(lambda κ: κ**2 * np.exp(-κ**2 * s**2 / 2) * j0(κ * r), 0, 20 / s, limit=500)[0]
        assert abs(half_gradient_gaussian(r, s) - direct) <= 1e-4 * half_gradient_gaussian(0.0, s)
    cfg = tv.params(tv.config("LV-ELVA"))
    ν, h = cfg.flexural_rigidity.poisson_ratio, 2e3
    x = np.arange(-MMS.width / 2, MMS.width / 2 + h, h)
    X, Y = np.meshgrid(x, x)
    D, _ = rigidity_derivatives(X, Y, cfg)
    φ = gaussian_derivatives(X, Y, s)
    M_xx, M_yy = -D[""] * (φ["xx"] + ν * φ["yy"]), -D[""] * (φ["yy"] + ν * φ["xx"])
    M_xy = -D[""] * (1 - ν) * φ["xy"]
    second = lambda f, axis: np.gradient(np.gradient(f, h, axis=axis), h, axis=axis)  # noqa: E731
    L = second(M_xx, 1) + 2 * np.gradient(np.gradient(M_xy, h, axis=1), h, axis=0) + second(M_yy, 0)
    exact = plate_operator(φ, D, ν)
    assert abs(L - exact).max() <= 1e-3 * abs(exact).max()


def test_steady_state():
    for n, dt in ((64, 20.0), (128, 10.0)):
        u, φ = run(n, dt, 80e3, lambda t: 1.0, lambda t: 0.0, uniform_viscosity=True)
        print(f"steady, {n} cells: max |u - φ| = {abs(u - φ).max():.2e}, corner {u[0, 0]:.1e}")
        assert abs(u - φ).max() <= MMS.tolerance and abs(u[0, 0]) <= MMS.tolerance


def test_transient():
    A, dA_dt = transient()
    u = {}
    for time_stepping, dt in (("euler", 8.0), ("euler", 4.0), ("rk4", 8.0)):
        u[time_stepping, dt], u_m = run(64, dt, 10e3, A, dA_dt, time_stepping)
        print(f"transient, {time_stepping} {dt:g} yr: max |u - u_m| = {abs(u[time_stepping, dt] - u_m).max():.2e}")
        assert abs(u[time_stepping, dt] - u_m).max() <= MMS.tolerance
    assert abs(u["euler", 8.0] - u["euler", 4.0]).max() <= 5e-4


if __name__ == "__main__":
    test_closed_forms()
    test_steady_state()
    test_transient()
