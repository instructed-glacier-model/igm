from functools import partial

import numpy as np
import tensorflow as tf

from ..utils import (
    Isostasy,
    get_green_function_values,
    interpolate_1d_to_2d,
    gauss_legendre_2d,
)


def green_function(x: np.ndarray, y: np.ndarray, rm: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Farrell's Green's function G(r) / (r 1e12), the vertical displacement per kg of point load, at
    the offsets (x, y): FastIsostasy's get_loadgreen, with its cutoffs at r < 1 cm and beyond the table.

    Parameters
    ----------
    x, y : np.ndarray
        Offsets in m, of one shape.
    rm, G : np.ndarray
        Farrell's table, get_green_function_values.

    Returns
    -------
    np.ndarray
        In m per kg, the shape of x.
    """
    r = np.hypot(x, y)
    value = interpolate_1d_to_2d(G, np.minimum(r, rm[-1]), rm) / (np.maximum(r, 0.01) * 1e12)
    return np.where(r < 0.01, G[0] / (rm[1] * 1e12), np.where(r > rm[-1], 0.0, value))


def green_remainder(x: np.ndarray, y: np.ndarray, rm: np.ndarray, G: np.ndarray) -> np.ndarray:
    """(G(r) - G(0)) / (r 1e12), the Green's function without its 1/r singularity, bounded at r = 0.

    Parameters
    ----------
    x, y : np.ndarray
        Offsets in m, of one shape.
    rm, G : np.ndarray
        Farrell's table, get_green_function_values.

    Returns
    -------
    np.ndarray
        In m per kg, the shape of x.
    """
    r = np.maximum(np.hypot(x, y), 0.01)
    return (interpolate_1d_to_2d(G, r, rm) - G[0]) / (r * 1e12)


def get_elastic_green(ny: int, nx: int, dx: float, quadrature_points: int = 4) -> tf.Tensor:
    """Farrell's (1972) Green's function integrated over a cell (centred on its node) at every offset
    two nodes of the grid can have, so that its convolution with the mass column in kg m^-2 is the
    displacement in m (Swierczek-Jereczek et al. 2024, eq. 7). As get_elastic_green in FastIsostasy,
    except that the kernel covers every offset rather than the domain size, and for the centre cell.

    Parameters
    ----------
    ny, nx : int
        The physical grid.
    dx : float
        Grid spacing in m.
    quadrature_points : int
        Gauss-Legendre points per cell side.

    Returns
    -------
    tf.Tensor
        The kernel in m per kg, (2 ny - 1, 2 nx - 1), float64, r = 0 at (ny - 1, nx - 1).
    """

    table = get_green_function_values()
    rm, G = np.asarray(table["rm"], np.float64), np.asarray(table["G"], np.float64)

    c_y, c_x, n = ny - 1, nx - 1, quadrature_points
    X, Y = np.meshgrid((np.arange(2 * nx - 1) - c_x) * dx, (np.arange(2 * ny - 1) - c_y) * dx)
    green = partial(green_function, rm=rm, G=G)
    kernel = gauss_legendre_2d(green, X - dx / 2, X + dx / 2, Y - dx / 2, Y + dx / 2, n)

    # The centre cell holds the 1/r singularity, which Gauss-Legendre underestimates by about 1/n
    # (16 % at n = 4). Its G(0)/r part has the closed form ∫∫ dA / r = 4 dx ln(1 + √2) over a square
    # of side dx, so only the bounded remainder (G(r) - G(0)) / r is left to the quadrature.
    remainder = partial(green_remainder, rm=rm, G=G)
    kernel[c_y, c_x] = gauss_legendre_2d(remainder, -dx / 2, dx / 2, -dx / 2, dx / 2, n) + (
        G[0] / 1e12 * 4 * dx * np.log(1 + np.sqrt(2))
    )
    return tf.constant(kernel, tf.float64)


@tf.function
def get_elastic_bed_displacement(isostasy_dict: Isostasy, thk: tf.Tensor) -> tf.Tensor:
    """The elastic bed displacement under the ice: the Green's function kernel convolved by FFT with
    the ice mass column (Swierczek-Jereczek et al. 2024, eq. 7, as FastIsostasy).

    Parameters
    ----------
    isostasy_dict : Isostasy
        For ice_density and elastic_green_fft.
    thk : tf.Tensor
        Ice thickness in m, (ny, nx).

    Returns
    -------
    tf.Tensor
        u_e in m, (ny, nx), float32, negative under the ice.
    """

    # Farrell's Green's function is per kg of load, so the load is the mass column, not the pressure,
    # on the true cell area (K dx)^2 (eq. 7)
    load = tf.cast(isostasy_dict.ice_density * thk * isostasy_dict.K**2, tf.float64)

    ny, nx = load.shape
    N_y, N_x = isostasy_dict.elastic_green_fft.shape
    fft_load = tf.signal.fft2d(
        tf.cast(tf.pad(load, [[0, N_y - ny], [0, N_x - nx]]), tf.complex128)
    )
    u = tf.math.real(tf.signal.ifft2d(isostasy_dict.elastic_green_fft * fft_load))
    return tf.cast(u[:ny, :nx], tf.float32)
