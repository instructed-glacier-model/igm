"""The viscous bed displacement against the analytical disc solution of Bueler et al. (2007), without
IGM (the CPU is enough): the step function of the process, get_bed_displacements, run as IGM would.

The benchmark is the isostasy_beuler one: 1000 m of ice on a 1000 km disc, 256 x 256 cells across
6000 km (x and y from 0), the parameter file's 88 km plate over a 1e21 Pa s half-space, one step every
100 yr for 50 kyr. The viscous displacement u along the row through the disc's centre is compared with
`analytical.viscdisc_finite` at 1000, 1500, 5000 and 50 000 yr, max |u - u_a| / max |u_a| ≤ 3 %
(2.2 %, 1.1 %, 0.3 %, 0.5 % on 2026-12-08). Earlier the error is a uniform offset over the whole
domain, 8.5 % at 500 yr: the Fourier method's zero wavenumber (the mean over the periodic, doubled
domain) responds at once, while the analytical half-space takes about a thousand years to subside
that far. The elastic displacement is computed by the same step but is not part of the analytical
solution.

LV-ELVA (FastIsostasy's method), 10 yr steps, is held to the same tolerance up to 5000 yr (2.3 %, 1.1 %,
0.6 %). The zero wavenumber is dropped from its explicit rate (the constant comes from the corner
condition); a floor on the wavenumber instead slowed the longest modes and cost 8.6 % at 1000 yr.

test_channel_scaling checks the Cathles (1975) channel factor against its limits and its plain
hyperbolic form; test_channel_methods_agree that both methods give the same response through
FastIsostasy's default channel (1e19 Pa s down to 400 km over 1e21 Pa s), which has no analytical
solution here. test_process_update runs the process itself, initialize and update, on an IGM-like
state.

    pytest tests/test_viscous.py      or      python tests/test_viscous.py   (prints the errors)
"""

import os
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import igm
import tensorflow as tf
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from igm.processes.isostasy import isostasy  # noqa: E402
from analytical import viscdisc_finite  # noqa: E402
from igm.processes.isostasy.isostasy import get_bed_displacements, get_isostasy  # noqa: E402
from igm.processes.isostasy.utils import Isostasy, get_channel_scaling, get_distortion_factor, get_flexural_rigidity, scale_viscosity  # noqa: E402


@dataclass(frozen=True)
class Benchmark:
    H_0: float = 1000.0
    R_0: float = 1000e3
    n: int = 256
    dx: float = 6000e3 / 255
    step: float = 100.0
    times: tuple = (1000.0, 1500.0, 5000.0, 50_000.0)
    radii: int = 24  # cells along the cross-section compared with the (slow) analytical integral
    tolerance: float = 0.03


BENCH = Benchmark()


def config(method="ELVA", channel=False, constants="ELVA"):
    """The isostasy section of the parameter file with the method set, its block carrying the
    constants of the named block (ELVA's are Bueler's, what the analytical solution wants; LV-ELVA's
    are FastIsostasy's), and FastIsostasy's default channel when asked."""
    cfg = OmegaConf.load(os.path.join(os.path.dirname(igm.__file__), "conf", "processes", "isostasy.yaml")).isostasy
    cfg.method = method
    for key in ("flexural_rigidity", "half_space"):
        cfg[method][key] = OmegaConf.to_container(cfg[constants][key])
    cfg[method].mantle.density = cfg[constants].mantle.density
    if channel:  # on either block: get_viscosity_scaling reads the keys from the method's block
        params(cfg).mantle.channel_boundaries, params(cfg).mantle.channel_viscosities = [400e3], [1e19]
    return cfg


def params(cfg):
    """The block of the method set in the isostasy section cfg."""
    return cfg[cfg.method]


def disc(n=BENCH.n, dx=BENCH.dx, R=BENCH.R_0):
    """The disc centred on the node (n // 2, n // 2)."""
    X, Y = np.meshgrid((np.arange(n) - n // 2) * dx, (np.arange(n) - n // 2) * dx)
    return tf.constant(np.where(np.hypot(X, Y) <= R, BENCH.H_0, 0.0).astype(np.float32))


def run(cfg, thk, times, step):
    """u along the row through the disc's centre at each time, stepping as IGM's update does."""
    n = thk.shape[0]
    isostasy_dict = get_isostasy(cfg, n, n, BENCH.dx)
    u, u_e, t, out = tf.zeros_like(thk), tf.zeros_like(thk), 0.0, {}
    for t_end in times:
        while t < t_end - 1e-6:
            u, u_e = get_bed_displacements(isostasy_dict, thk, u, tf.constant(step, tf.float32))
            t += step
        out[t_end] = u.numpy()[n // 2].astype(np.float64)
    return out


def analytical(cfg, r, t):
    p = params(cfg)
    D = get_flexural_rigidity(p.flexural_rigidity.lithosphere_thickness, p.flexural_rigidity.poisson_ratio,
                              p.flexural_rigidity.youngs_modulus)
    return viscdisc_finite(BENCH.H_0, BENCH.R_0, r, t, g=cfg.gravity, ρ_i=cfg.ice_density,
                           ρ_m=p.half_space.density, η=p.half_space.viscosity, D=D)


def errors(cfg, step=BENCH.step, times=BENCH.times):
    thk = disc()
    profiles = run(cfg, thk, times, step)
    cells = np.unique(np.linspace(0, BENCH.n // 2 - 1, BENCH.radii).round().astype(int))
    r = cells * BENCH.dx
    return {t: float(np.max(abs(u[BENCH.n // 2 + cells] - analytical(cfg, r, t))) / np.max(abs(analytical(cfg, r, t))))
            for t, u in profiles.items()}


def test_elva_disc():
    e = errors(config("ELVA"))
    print({t: round(v, 4) for t, v in e.items()})
    assert max(e.values()) <= BENCH.tolerance


def test_lv_elva_disc():
    e = errors(config("LV-ELVA"), step=10.0, times=BENCH.times[:3])
    print({t: round(v, 4) for t, v in e.items()})
    assert max(e.values()) <= BENCH.tolerance


def test_elastic_feedback():
    """With a lithosphere density the elastically displaced lithosphere counts as displaced mantle:
    under the wide disc the viscous equilibrium is (rho_i H + rho_l u_e) / rho_m, local isostasy with
    the elastic displacement taken off, not rho_i H / rho_m."""
    cfg = config("ELVA")
    params(cfg).flexural_rigidity.density = 3200.0
    thk, n = disc(), BENCH.n
    isostasy_dict = get_isostasy(cfg, n, n, BENCH.dx)
    u = tf.zeros_like(thk)
    for _ in range(500):
        u, u_e = get_bed_displacements(isostasy_dict, thk, u, tf.constant(100.0, tf.float32))
    centre = (n // 2, n // 2)
    expected = -(cfg.ice_density * BENCH.H_0 + 3200.0 * u_e[centre]) / params(cfg).half_space.density
    print(float(u[centre]), float(expected), float(u_e[centre]))
    assert u_e[centre] < -30 and abs(u[centre] - expected) <= 0.02 * abs(expected)


def test_viscosity_scaling():
    """FastIsostasy's Appendix C: with nu = 0.28, 1e21 -> 1.09e21, 1e20 -> 2.97e20, 1e22 -> 4.02e21; off, unchanged."""
    p = params(config("LV-ELVA"))
    p.flexural_rigidity.poisson_ratio = 0.28
    η = tf.constant([1e20, 1e21, 1e22], tf.float32)
    assert np.array_equal(scale_viscosity(p, η).numpy(), η.numpy())
    p.half_space.effective_viscosity_scaling = True
    assert np.allclose(scale_viscosity(p, η).numpy(), [2.97e20, 1.094e21, 4.02e21], rtol=5e-3)


def test_channel_scaling():
    """1 at long wavelengths, the viscosity ratio at short ones, 1 for a channel like the half-space,
    and the plain cosh/sinh form of Cathles (1975) where that does not overflow."""
    T, ν = 312e3, 0.01
    κ = tf.constant([0.0, 1e-9, 1e-3], tf.float32)
    assert np.allclose(get_channel_scaling(κ, T, ν).numpy(), [1.0, 1.0, ν], rtol=1e-3)
    assert np.allclose(get_channel_scaling(κ, T, 1.0).numpy(), 1.0)
    x = np.array([0.1, 1.0, 3.0])
    C, S = np.cosh(x), np.sinh(x)
    direct = ((2 * ν * C * S + (1 - ν**2) * x**2 + ν**2 * S**2 + C**2)
              / ((ν + 1 / ν) * C * S + (ν - 1 / ν) * x + S**2 + C**2))
    assert np.allclose(get_channel_scaling(tf.constant(x / T, tf.float64), T, ν).numpy(), direct, rtol=1e-6)


def test_channel_methods_agree():
    """ELVA and LV-ELVA see the channel through the same factor on the viscosity, so they
    agree on the 400 km disc as they do without it; the channel speeds the subsidence up. The explicit
    step is stable only up to 0.2 yr with the channel (Euler; 0.4 yr with RK4), a hundredth of the
    half-space's limit: the channel's short wavelengths relax a hundred times faster. The profiles are
    compared relative to their ends, as the corner condition does before the next step: ELVA's step
    returns the zero wavenumber at its trapezoidal value, a uniform offset of twice the mean load over
    the FFT grid in local isostasy, which at 100 yr is most of the response."""
    thk, times = disc(128, R=400e3), (100.0, 300.0)
    u = {(method, channel): run(config(method, channel), thk, times, 100.0 if method == "ELVA" else 0.2)
         for method in ("ELVA", "LV-ELVA") for channel in (False, True)}
    for channel in (False, True):
        for t in times:
            a, b = (u[(method, channel)][t] for method in ("ELVA", "LV-ELVA"))
            a, b = a - a[[0, -1]].mean(), b - b[[0, -1]].mean()
            print(channel, t, round(abs(a - b).max() / abs(a).max(), 4), a.min(), b.min())
            assert abs(a - b).max() / abs(a).max() <= 0.05
    assert u[("ELVA", True)][300.0].min() < 2 * u[("ELVA", False)][300.0].min()


def test_lv_elva_step():
    """The explicit LV step traces as a graph and keeps the symmetry of a 400 km disc well inside a
    128-cell domain (its accuracy against the analytical solution is the LV tests' business)."""
    cfg, thk = config("LV-ELVA"), disc(128, R=400e3)
    isostasy_dict = get_isostasy(cfg, 128, 128, BENCH.dx)
    u = tf.zeros_like(thk)
    for _ in range(10):
        u, u_e = get_bed_displacements(isostasy_dict, thk, u, tf.constant(10.0, tf.float32))
    u, u_e = u.numpy(), u_e.numpy()
    assert np.all(np.isfinite(u)) and u.min() < 0 and u[64, 64] == u.min() and u_e[64, 64] == u_e.min()
    u = u[1:, 1:]  # the disc is centred on node 64 of 128, whose mirror image leaves out row and column 0
    assert np.allclose(u, u[::-1, ::-1], atol=1e-4 * abs(u).max()) and np.allclose(u, u.T, atol=1e-4 * abs(u).max())


def test_process_update():
    """initialize and update on an IGM-like state: topg moves by the change of the bed displacement,
    the sum of the viscous and elastic ones, once every `frequency` years and not in between."""
    cfg = OmegaConf.create({"processes": {"time": {"start": 0.0}, "isostasy": config("ELVA")}})
    thk = disc(64, R=400e3)
    state = SimpleNamespace(thk=tf.Variable(thk), topg=tf.Variable(tf.zeros_like(thk)),
                            t=tf.Variable(0.0), dx=tf.constant(BENCH.dx))
    isostasy.initialize(cfg, state)
    assert isinstance(state.isostasy, Isostasy) and state.isostasy.method == "ELVA"
    last = 0.0
    for t in (50.0, 100.0, 150.0, 300.0):
        state.t.assign(t)
        topg_before = state.topg.numpy().copy()
        isostasy.update(cfg, state)
        if t in (100.0, 300.0):
            last = t
            assert not np.array_equal(state.topg.numpy(), topg_before)
            assert np.allclose(state.topg.numpy(), state.bed_displacement.numpy())
            assert np.allclose(state.bed_displacement.numpy(),
                               (state.viscous_displacement + state.elastic_displacement).numpy())
        else:
            assert np.array_equal(state.topg.numpy(), topg_before)
        assert state.last_time_isostasy == last
    assert state.topg.numpy().min() < -40 and state.elastic_displacement.numpy().min() < 0


def test_distortion_factor():
    """K of a polar stereographic grid: 2 / (1 + sin phi_ts) at the pole, 1 at the latitude of true
    scale, the same for either hemisphere; and the default is a flat domain, K = 1."""
    φ_ts, R = -71.0, 6371e3
    r_ts = 2 * R * (1 + np.sin(np.radians(71))) / 2 * np.tan(np.radians(45 - 71 / 2))  # Snyder eq. 21-7
    x = tf.constant([0.0, r_ts, -r_ts], tf.float32)
    K = get_distortion_factor(x, tf.constant([0.0], tf.float32), φ_ts).numpy()
    assert np.allclose(K, [2 / (1 + np.sin(np.radians(71))), 1.0, 1.0], rtol=1e-6)
    assert np.allclose(K, get_distortion_factor(x, tf.constant([0.0]), -φ_ts).numpy())
    assert np.all(get_isostasy(config("LV-ELVA"), 8, 8, BENCH.dx).K.numpy() == 1)


def test_distortion_factor_rescales_the_grid():
    """A uniform K = c is a grid of true spacing c dx: LV-ELVA's viscous displacement on (dx, K = c)
    equals that on (c dx, K = 1), and the elastic displacement carries the c^2 of the true cell area."""
    c, n, thk = 1.25, 64, disc(64, R=400e3)
    cfg = config("LV-ELVA")  # Bueler's constants: no lithosphere density, so u_e does not feed back
    K = tf.fill((n, n), tf.constant(c, tf.float32))
    distorted = get_isostasy(cfg, n, n, BENCH.dx, distortion_factor=K)
    rescaled = get_isostasy(cfg, n, n, c * BENCH.dx)
    u_d = u_r = tf.zeros_like(thk)
    for _ in range(10):
        u_d, u_e_d = get_bed_displacements(distorted, thk, u_d, tf.constant(10.0, tf.float32))
        u_r, u_e_r = get_bed_displacements(rescaled, thk, u_r, tf.constant(10.0, tf.float32))
    assert u_d.numpy().min() < 0
    assert np.allclose(u_d.numpy(), u_r.numpy(), rtol=1e-4, atol=1e-5 * abs(u_r.numpy()).max())
    flat_u_e = get_bed_displacements(get_isostasy(cfg, n, n, BENCH.dx), thk, u_d, tf.constant(10.0, tf.float32))[1]
    assert np.allclose(u_e_d.numpy(), c**2 * flat_u_e.numpy(), rtol=1e-5)


if __name__ == "__main__":
    for t, v in errors(config("ELVA")).items():
        print(f"ELVA, {t:>8.0f} yr: max |u - u_a| / max |u_a| = {v:.4f}")
    for t, v in errors(config("LV-ELVA"), step=10.0, times=BENCH.times[:3]).items():
        print(f"LV-ELVA, {t:>8.0f} yr: max |u - u_a| / max |u_a| = {v:.4f}")
