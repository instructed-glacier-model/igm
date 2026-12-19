import math
from typing import Tuple

import tensorflow as tf


def get_wavenumbers(N: int, dx: float) -> tf.Tensor:
    """|k| of the N points of a padded FFT axis, in FFT order.

    Parameters
    ----------
    N : int
        Points of the axis.
    dx : float
        Grid spacing in m.

    Returns
    -------
    tf.Tensor
        (N,), float32, spacing 2 pi / (N dx) in m^-1: 0 up to N / 2 then back down to 1.
    """
    k = tf.concat([tf.range(N / 2), tf.range(N / 2, 0, delta=-1)], axis=0)
    return k * (2 * math.pi / (N * dx))


def pad_to_target(tensor: tf.Tensor, N_y: int, N_x: int) -> Tuple[tf.Tensor, int, int]:
    """The field zero-padded to the FFT grid, centred, an odd remainder's extra row or column at the
    bottom or right.

    Parameters
    ----------
    tensor : tf.Tensor
        (ny, nx).
    N_y, N_x : int
        The FFT grid, at least (ny, nx).

    Returns
    -------
    padded : tf.Tensor
        (N_y, N_x).
    pad_top, pad_left : int
        The offsets to crop the field back out.
    """
    ny, nx = tensor.shape[0], tensor.shape[1]
    pad_top = (N_y - ny) // 2
    pad_bottom = N_y - ny - pad_top
    pad_left = (N_x - nx) // 2
    pad_right = N_x - nx - pad_left
    padded = tf.pad(tensor, [[pad_top, pad_bottom], [pad_left, pad_right]], constant_values=0)
    return padded, pad_top, pad_left


def reflect_indices(n: int, N: int) -> tf.Tensor:
    """The index into n points of each of N points reflecting them, (N - n) // 2 of them before.

    Parameters
    ----------
    n : int
        Points of the field.
    N : int
        Points of the padded axis.

    Returns
    -------
    tf.Tensor
        (N,), int32, each in [0, n).
    """
    period = 2 * (n - 1)
    i = (tf.range(N) - (N - n) // 2) % period
    return tf.where(i < n, i, period - i)


def reflect_pad(field: tf.Tensor, N_y: int, N_x: int) -> tf.Tensor:
    """tf.pad's REFLECT up to the FFT grid for pads of any width (tf.pad stops at n - 1), the
    remainder to the bottom and right as in pad_to_target.

    Parameters
    ----------
    field : tf.Tensor
        (ny, nx).
    N_y, N_x : int
        The FFT grid.

    Returns
    -------
    tf.Tensor
        (N_y, N_x), the dtype of field.
    """

    rows = reflect_indices(field.shape[0], N_y)
    cols = reflect_indices(field.shape[1], N_x)
    return tf.gather(tf.gather(field, rows, axis=0), cols, axis=1)


def get_distortion_factor(x: tf.Tensor, y: tf.Tensor, true_scale_latitude: float, radius: float = 6371e3) -> tf.Tensor:
    """K of a polar stereographic grid, FastIsostasy's correction for the projection's distortion: the
    true length of a cell side over its projected length, 1 at the latitude of true scale and larger
    towards the pole, from Snyder's (1987) scale factor (eqs. 21-4 and 21-7) inverted.

    Parameters
    ----------
    x, y : tf.Tensor
        Projected coordinates of the nodes in m, (nx,) and (ny,), with the pole at the origin.
    true_scale_latitude : float
        Latitude of true scale in degrees; its sign selects the pole.
    radius : float
        Earth's radius in m.

    Returns
    -------
    tf.Tensor
        K, (ny, nx), float32.
    """

    φ_ts = abs(math.radians(float(true_scale_latitude)))
    k_0 = (1 + math.sin(φ_ts)) / 2  # the scale at the pole
    X, Y = tf.meshgrid(tf.cast(x, tf.float64), tf.cast(y, tf.float64))
    φ = math.pi / 2 - 2 * tf.atan(tf.sqrt(X**2 + Y**2) / (2 * radius * k_0))  # the latitude of each node
    return tf.cast((1 + tf.sin(φ)) / (2 * k_0), tf.float32)


def apply_boundary_conditions(bed_displacement: tf.Tensor) -> tf.Tensor:
    """The corner condition of Swierczek-Jereczek et al. (2024) eq. 15, FastIsostasy's stand-in for
    u = 0 far from the load: the mean of the four corners is subtracted.

    Parameters
    ----------
    bed_displacement : tf.Tensor
        (ny, nx).

    Returns
    -------
    tf.Tensor
        (ny, nx), with its corners' mean at zero.
    """

    corner_means = 0.25 * (
        bed_displacement[0, 0]
        + bed_displacement[-1, -1]
        + bed_displacement[0, -1]
        + bed_displacement[-1, 0]
    )

    return bed_displacement - corner_means
