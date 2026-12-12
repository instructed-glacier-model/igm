from typing import Callable, Tuple, Union

import numpy as np
import tensorflow as tf
from scipy.interpolate import interp1d


def second_derivative(
    surface: tf.Tensor, dx: float, dy: float, axis: int = -1, mixed: bool = False
) -> Union[tf.Tensor, Tuple[tf.Tensor, tf.Tensor]]:
    """Second derivatives of a field by finite differences, Swierczek-Jereczek et al. (2024) eq. 2:
    central inside, one-sided at the edges.

    Parameters
    ----------
    surface : tf.Tensor
        (ny, nx), y along axis 0 and x along axis 1.
    dx, dy : float
        Grid spacings in m.
    axis : int
        0 for d2u/dy2, 1 for d2u/dx2, -1 for both; ignored when mixed.
    mixed : bool
        True for d2u/dxdy.

    Returns
    -------
    tf.Tensor or tuple of tf.Tensor
        d2u/dxdy, or the derivative along the axis, or (d2u/dx2, d2u/dy2); each (ny, nx).

    Raises
    ------
    ValueError
        When surface is not of rank 2.
    """

    if len(surface.shape) != 2:  # static, so that it also traces inside a tf.function
        raise ValueError("Only 2D surfaces are supported: reshape the input to a rank 2 tensor (n, m).")

    if mixed:
        return _mixed_derivative(surface, dx, dy)
    return _second_derivative(surface, dx, dy, axis)


def _mixed_derivative(u: tf.Tensor, dx: float, dy: float) -> tf.Tensor:
    """d2u/dxdy: central inside; one-sided across an edge but central along it, so that a symmetric
    field keeps its mirror symmetry; one-sided at the corners.

    Parameters
    ----------
    u : tf.Tensor
        (ny, nx).
    dx, dy : float
        Grid spacings in m.

    Returns
    -------
    tf.Tensor
        (ny, nx).
    """

    interior = (u[2:, 2:] - u[2:, :-2] - u[:-2, 2:] + u[:-2, :-2]) / (4 * dx * dy)
    top = (u[1, 2:] - u[1, :-2] - u[0, 2:] + u[0, :-2]) / (2 * dx * dy)
    bottom = (u[-1, 2:] - u[-1, :-2] - u[-2, 2:] + u[-2, :-2]) / (2 * dx * dy)
    left = (u[2:, 1] - u[:-2, 1] - u[2:, 0] + u[:-2, 0]) / (2 * dx * dy)
    right = (u[2:, -1] - u[:-2, -1] - u[2:, -2] + u[:-2, -2]) / (2 * dx * dy)
    corners = [(u[1, 1] - u[1, 0] - u[0, 1] + u[0, 0]) / (dx * dy),
               (u[1, -1] - u[1, -2] - u[0, -1] + u[0, -2]) / (dx * dy),
               (u[-1, 1] - u[-1, 0] - u[-2, 1] + u[-2, 0]) / (dx * dy),
               (u[-1, -1] - u[-1, -2] - u[-2, -1] + u[-2, -2]) / (dx * dy)]

    top_row = tf.concat([corners[0][None], top, corners[1][None]], axis=0)[None, :]
    bottom_row = tf.concat([corners[2][None], bottom, corners[3][None]], axis=0)[None, :]
    middle = tf.concat([left[:, None], interior, right[:, None]], axis=1)
    return tf.concat([top_row, middle, bottom_row], axis=0)


def _second_derivative(
    u: tf.Tensor, dx: float, dy: float, axis: int
) -> Union[tf.Tensor, Tuple[tf.Tensor, tf.Tensor]]:
    """d2u/dy2 (axis 0), d2u/dx2 (axis 1) or both (axis -1): central inside, one-sided at the edges.

    Parameters
    ----------
    u : tf.Tensor
        (ny, nx).
    dx, dy : float
        Grid spacings in m.
    axis : int
        0, 1 or -1.

    Returns
    -------
    tf.Tensor or tuple of tf.Tensor
        The derivative, or (d2u/dx2, d2u/dy2) for axis -1; each (ny, nx).
    """

    if axis != 1:
        d2_dy2 = tf.concat([
            (u[2, :] - 2 * u[1, :] + u[0, :])[None, :],
            u[2:, :] - 2 * u[1:-1, :] + u[:-2, :],
            (u[-1, :] - 2 * u[-2, :] + u[-3, :])[None, :],
        ], axis=0) / dy**2

    if axis != 0:
        d2_dx2 = tf.concat([
            (u[:, 2] - 2 * u[:, 1] + u[:, 0])[:, None],
            u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2],
            (u[:, -1] - 2 * u[:, -2] + u[:, -3])[:, None],
        ], axis=1) / dx**2

    if axis == 0:
        return d2_dy2
    if axis == 1:
        return d2_dx2
    return d2_dx2, d2_dy2


def interpolate_1d_to_2d(values: np.ndarray, distances: np.ndarray, rm: np.ndarray) -> np.ndarray:
    """A table interpolated linearly at given distances, extrapolated beyond it.

    Parameters
    ----------
    values : np.ndarray
        The table's values, (n,).
    distances : np.ndarray
        Where to evaluate, any shape.
    rm : np.ndarray
        The table's distances, (n,), increasing.

    Returns
    -------
    np.ndarray
        The shape of distances.
    """
    return interp1d(rm, values, kind="linear", fill_value="extrapolate")(distances)


def gauss_legendre_2d(
    f: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x_1: Union[float, np.ndarray],
    x_2: Union[float, np.ndarray],
    y_1: Union[float, np.ndarray],
    y_2: Union[float, np.ndarray],
    n: int = 4,
) -> Union[float, np.ndarray]:
    """The integral of f over [x_1, x_2] x [y_1, y_2] with n x n Gauss-Legendre points, exact for
    polynomials of degree 2 n - 1 in each variable (FastIsostasy's quadrature2D).

    Parameters
    ----------
    f : callable
        f(x, y) on arrays of one shape, returning that shape.
    x_1, x_2, y_1, y_2 : float or np.ndarray
        The limits; arrays of one shape integrate that many cells at once.
    n : int
        Points per side.

    Returns
    -------
    float or np.ndarray
        The integrals, the shape of the limits.
    """

    s, w = np.polynomial.legendre.leggauss(n)
    x_1, x_2, y_1, y_2 = (np.asarray(a, np.float64) for a in (x_1, x_2, y_1, y_2))
    h_x, h_y = (x_2 - x_1) / 2, (y_2 - y_1) / 2
    integral = 0.0
    for s_i, w_i in zip(s, w):
        for s_j, w_j in zip(s, w):
            integral = integral + w_i * w_j * f(x_1 + h_x * (1 + s_i), y_1 + h_y * (1 + s_j))
    return integral * h_x * h_y
