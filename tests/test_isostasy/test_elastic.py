"""The elastic bed displacement: the 2D Gauss-Legendre quadrature, then the Green's function kernel
and its convolution with the ice load, without IGM (the CPU is enough).

The kernel is Farrell's (1972) Green's function G(r) / (r 1e12), the vertical displacement in m per kg
of point load, integrated over each cell (get_elastic_green). The references here are built from the
same table and nothing else, so they test the quadrature, the cell layout, the units and the FFT
convolution, not the table:

    cell integrals       the piecewise-linear table integrated in polar coordinates around the
                         singularity (centre cell, to 1e-4: the table's kinks limit the quadrature)
                         or with 32 x 32 points (other cells);
    point load           one loaded cell displaces every cell by its mass times the kernel entry;
    disc load            1000 m of ice on a 1000 km disc, the Lingle & Clark (1985) load, on the
                         isostasy_beuler grid (256 x 256 cells across 6000 km) and on a 192 x 256 one:
                         u(r) = ρ_i H / 1e12 ∫ dθ ∫ G(s) ds over the chord of the disc through the point.

    pytest tests/test_elastic.py      or      python tests/test_elastic.py

The latter prints the disc errors at each radius and draws the profile, outputs/elastic_tests/elastic_disc.png.
"""

import os
import sys
from dataclasses import dataclass

import numpy as np
import pytest
import igm
import tensorflow as tf
from omegaconf import OmegaConf
from scipy.integrate import quad
from scipy.special import erf

from igm.processes.isostasy.isostasy import get_isostasy  # noqa: E402
from igm.processes.isostasy.elastic.src import get_elastic_bed_displacement, get_elastic_green  # noqa: E402
from igm.processes.isostasy.utils import gauss_legendre_2d, get_green_function_values  # noqa: E402


@dataclass(frozen=True)
class Disc:
    H: float = 1000.0
    R: float = 1000e3
    dx: float = 6000e3 / 255  # the isostasy_beuler grid
    radii_km: tuple = (0, 250, 500, 750, 900, 1100, 1500, 2000)
    tolerance: float = 0.01  # of |u(0)|; the FFT solution is within 0.2 % at every radius


DISC = Disc()
TABLE = get_green_function_values()
RM, G = np.asarray(TABLE["rm"], np.float64), np.asarray(TABLE["G"], np.float64)


def config():
    return OmegaConf.load(os.path.join(os.path.dirname(igm.__file__), "conf", "processes", "isostasy.yaml")).isostasy


def disc(ny, nx, dx=DISC.dx, H=DISC.H, R=DISC.R):
    """Ice thickness of the disc centred on the node (ny // 2, nx // 2); R = 0 gives an empty grid."""
    X, Y = np.meshgrid((np.arange(nx) - nx // 2) * dx, (np.arange(ny) - ny // 2) * dx)
    return tf.constant(np.where(np.hypot(X, Y) <= R, H, 0.0).astype(np.float32))


def green_cumulative(x):
    """∫_0^x G(s) ds, exact for the piecewise-linear table (G = 0 beyond its last distance)."""
    x = np.minimum(np.asarray(x, np.float64), RM[-1])
    k = np.minimum(np.searchsorted(RM, x, side="right") - 1, len(RM) - 2)
    C = np.concatenate([[0.0], np.cumsum(0.5 * (G[1:] + G[:-1]) * np.diff(RM))])
    d = x - RM[k]
    return C[k] + G[k] * d + 0.5 * (G[k + 1] - G[k]) / (RM[k + 1] - RM[k]) * d**2


def centre_cell_integrand(θ, dx):
    return green_cumulative(dx / 2 / np.cos(θ))


def centre_cell_reference(dx):
    """∫∫ G(r) / (r 1e12) dA over the square of side dx around r = 0, in polar coordinates."""
    return 8 * quad(centre_cell_integrand, 0, np.pi / 4, args=(dx,))[0] / 1e12


def chord(θ, r_0, R):
    """∫ G(s) ds along the ray from a point at r_0 in the direction θ, over its chord of the disc."""
    half = np.sqrt(max(R**2 - (r_0 * np.sin(θ)) ** 2, 0.0))
    far = green_cumulative(-r_0 * np.cos(θ) + half)
    return far if r_0 <= R else far - green_cumulative(-r_0 * np.cos(θ) - half)


def disc_reference(r_0, mass, R=DISC.R):
    """u(r_0) under a disc of mass per area `mass`: ∫ dθ ∫ G(s) ds along the chord from the point."""
    if r_0 <= R:
        integral = quad(chord, 0, 2 * np.pi, args=(r_0, R), limit=200)[0]
    else:
        α = np.arcsin(R / r_0)
        integral = 2 * quad(chord, np.pi - α, np.pi, args=(r_0, R), limit=200)[0]
    return mass * integral / 1e12


def polynomial(x, y):
    return x**3 * y**2


def gaussian(x, y):
    return np.exp(-(x**2) - y**2)


def sine_product(x, y):
    return np.sin(x) * np.sin(y)


def inverse_r(x, y):
    return 1 / np.hypot(x, y)


def test_quadrature_polynomial_exact():
    assert gauss_legendre_2d(polynomial, 0, 2, -1, 3, n=2) == pytest.approx(4 * 28 / 3, rel=1e-13)


def test_quadrature_gaussian():
    assert gauss_legendre_2d(gaussian, -3, 3, -3, 3, n=24) == pytest.approx(np.pi * erf(3) ** 2, rel=1e-12)


def test_quadrature_cells():
    """Array limits: a 7 x 5 tiling of [0, π]² whose cell integrals of sin x sin y add up to 4."""
    x, y = np.linspace(0, np.pi, 8), np.linspace(0, np.pi, 6)
    X_1, Y_1 = np.meshgrid(x[:-1], y[:-1])
    X_2, Y_2 = np.meshgrid(x[1:], y[1:])
    cells = gauss_legendre_2d(sine_product, X_1, X_2, Y_1, Y_2, n=6)
    assert cells.shape == (5, 7)
    assert cells.sum() == pytest.approx(4.0, rel=1e-10)


def test_quadrature_singular_cell():
    """1/r over a square around r = 0 converges only like 1/n: the reason the centre cell is special."""
    exact = 4 * np.log(1 + np.sqrt(2))
    errors = [abs(gauss_legendre_2d(inverse_r, -0.5, 0.5, -0.5, 0.5, n) / exact - 1) for n in (4, 16, 64)]
    assert errors[0] < 0.2 and errors[0] > errors[1] > errors[2] > 0.005


def test_kernel_symmetry():
    kernel = get_elastic_green(48, 64, DISC.dx).numpy()
    assert kernel.shape == (95, 127)
    assert np.all(kernel <= 0) and kernel[47, 63] == kernel.min()
    assert np.allclose(kernel, kernel[::-1, ::-1]) and np.allclose(kernel, kernel[::-1, :])
    assert np.allclose(kernel[:, 63 - 47:63 + 48], kernel[:, 63 - 47:63 + 48].T)


def test_kernel_centre_cell():
    """The table's kinks (11 m, 111 m, 1.1 km, 2.2 km, ...) limit the 4 x 4 quadrature of the remainder:
    0.4 % once the cell spans a dozen of them, which is 0.4 % of 4 % of a broad load's response."""
    for dx, tolerance in ((1e3, 1e-4), (23.5e3, 1e-4), (100e3, 5e-3)):
        kernel = get_elastic_green(16, 16, dx).numpy()
        assert kernel[15, 15] == pytest.approx(centre_cell_reference(dx), rel=tolerance)


def test_kernel_cells():
    """Every other cell against a 32 x 32 point integration of the same Green's function."""
    dx, c = DISC.dx, 31
    kernel = get_elastic_green(32, 32, dx).numpy()
    fine = get_elastic_green(32, 32, dx, quadrature_points=32).numpy()
    assert fine[c, c] == pytest.approx(centre_cell_reference(dx), rel=1e-5)
    for (j, i), tolerance in (((c, c + 1), 1e-3), ((c + 3, c + 2), 1e-6), ((c - 20, c - 7), 1e-9), ((0, 0), 1e-9)):
        assert kernel[j, i] == pytest.approx(fine[j, i], rel=tolerance)
    # The far cells are G(r) / (r 1e12) dx² to the accuracy of the midpoint rule
    r = np.hypot(20, 7) * dx
    assert kernel[c - 20, c - 7] == pytest.approx(np.interp(r, RM, G) / (r * 1e12) * dx**2, rel=1e-3)


@pytest.mark.parametrize("cell", [(24, 32), (45, 3)], ids=["centre", "near_edge"])
def test_point_load(cell):
    """One loaded cell: u = ρ_i H times the kernel centred on that cell, and nothing wraps around."""
    cfg = config()
    isostasy_dict = get_isostasy(cfg, 48, 64, DISC.dx)
    thk = np.zeros((48, 64), np.float32)
    thk[cell] = 1000.0
    u = get_elastic_bed_displacement(isostasy_dict, tf.constant(thk)).numpy().astype(np.float64)
    kernel = get_elastic_green(48, 64, DISC.dx).numpy()
    j, i = cell
    expected = kernel[47 - j:95 - j, 63 - i:127 - i] * cfg.ice_density * 1000.0
    assert u[cell] == u.min()
    assert np.allclose(u, expected, rtol=1e-5, atol=1e-6 * abs(expected).max())


def disc_errors(ny, nx):
    cfg = config()
    u = get_elastic_bed_displacement(get_isostasy(cfg, ny, nx, DISC.dx), disc(ny, nx)).numpy()
    u = u[ny // 2].astype(np.float64)
    mass = cfg.ice_density * DISC.H
    rows = []
    for r_km in DISC.radii_km:
        i = nx // 2 + int(round(r_km * 1e3 / DISC.dx))
        r = (i - nx // 2) * DISC.dx
        rows.append((r / 1e3, u[i], disc_reference(r, mass)))
    return rows


@pytest.mark.parametrize("shape", [(256, 256), (192, 256)], ids=["square", "rectangle"])
def test_disc(shape):
    rows = disc_errors(*shape)
    u_0 = rows[0][2]
    assert u_0 == pytest.approx(2 * np.pi * green_cumulative(DISC.R) * 910.0 * DISC.H / 1e12)  # -42.6 m
    for r, u, u_ref in rows:
        assert abs(u - u_ref) <= DISC.tolerance * abs(u_0), f"r = {r:.0f} km: {u:.2f} vs {u_ref:.2f} m"


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    cfg = config()
    u = get_elastic_bed_displacement(get_isostasy(cfg, 256, 256, DISC.dx), disc(256, 256)).numpy()[128]
    x = (np.arange(256) - 128) * DISC.dx / 1e3
    mass = cfg.ice_density * DISC.H
    r_ref = np.linspace(0, x.max(), 121)
    u_ref = [disc_reference(r * 1e3, mass) for r in r_ref]

    print(f"{'r (km)':>8} {'u FFT (m)':>10} {'u ref (m)':>10} {'error / |u(0)|':>15}")
    for r, u_k, u_r in disc_errors(256, 256):
        print(f"{r:8.0f} {u_k:10.2f} {u_r:10.2f} {abs(u_k - u_r) / abs(u_ref[0]):15.4f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, u, color="C0", lw=1.5, label="FFT convolution, Gauss-Legendre kernel")
    ax.plot(r_ref, u_ref, "k--", lw=1, label="direct integration of Farrell's Green's function")
    ax.plot(-r_ref, u_ref, "k--", lw=1)
    ax.axvspan(-DISC.R / 1e3, DISC.R / 1e3, color="0.9", zorder=0, label="ice disc, 1000 m")
    ax.set_xlabel("distance from the disc centre (km)")
    ax.set_ylabel("elastic bed displacement (m)")
    ax.set_title("Elastic response to a 1000 m, 1000 km ice disc (Lingle & Clark, 1985)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, "elastic_disc.png"), dpi=200, bbox_inches="tight")
    print("figure:", os.path.join(folder, "elastic_disc.png"))
