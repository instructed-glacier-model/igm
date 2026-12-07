#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

from typing import Optional, Tuple

import tensorflow as tf

from igm.processes.iceflow.discretization.vertical.utils import apply_vertical_map
from igm.processes.thk.boundary import BoundaryConditions


@tf.function(autograph=False)
def compute_advection_upwind(
    U: tf.Tensor,
    V: tf.Tensor,
    V_U_to_E: tf.Tensor,
    E: tf.Tensor,
    dx: tf.Tensor,
    boundaries: BoundaryConditions = BoundaryConditions("zero", "zero", "zero", "zero"),
    x_mask: Optional[tf.Tensor] = None,
    y_mask: Optional[tf.Tensor] = None,
    ghosts: Tuple[Optional[tf.Tensor], ...] = (None, None, None, None),
    x_only: bool = False,
    exclude_mask: Optional[tf.Tensor] = None,
) -> tf.Tensor:
    """
    TensorFlow function to compute horizontal advection using upwind scheme.

    Approximates u ∂E/∂x + v ∂E/∂y with first-order upwind differences.

    Args:
        U: Horizontal velocity in x-direction (m yr^-1).
        V: Horizontal velocity in y-direction (m yr^-1).
        V_U_to_E: Map velocity DOFs to values at enthalpy nodes (Ndof_E, Ndof_U).
        E: Enthalpy field (J kg^-1).
        dx: Horizontal grid spacing (m).
        boundaries: Resolved left/right/top/bottom modes; periodic axes wrap.
        x_mask, y_mask: Active faces, blocking upwind gradients across mask edges.
        ghosts: Initial enthalpy edge profiles for prescribed inflow sides.
        x_only: Ignore transverse advection for independent x-flowlines.
        exclude_mask: Columns without horizontal thermal advection.

    Returns:
        Advective rate of change of enthalpy (J kg^-1 yr^-1).
    """
    U = apply_vertical_map(V_U_to_E, U)
    V = apply_vertical_map(V_U_to_E, V)

    Ex, Ey = _pad_boundaries(E, boundaries, ghosts)

    gradient_x = (Ex[..., 1:] - Ex[..., :-1]) / dx
    if x_mask is not None:
        gradient_x *= tf.cast(x_mask, E.dtype)
    rate = U * tf.where(U > 0.0, gradient_x[..., :-1], gradient_x[..., 1:])
    if not x_only:
        gradient_y = (Ey[..., 1:, :] - Ey[..., :-1, :]) / dx
        if y_mask is not None:
            gradient_y *= tf.cast(y_mask, E.dtype)
        rate += V * tf.where(V > 0.0, gradient_y[..., :-1, :], gradient_y[..., 1:, :])
    if exclude_mask is not None:
        rate = tf.where(exclude_mask[None], 0.0, rate)
    return rate


def _pad_boundaries(
    E: tf.Tensor,
    boundaries: BoundaryConditions,
    ghosts: Tuple[Optional[tf.Tensor], ...],
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Extend each axis using periodic neighbours, prescribed ghosts or its edge."""
    left, right, top, bottom = boundaries
    gl, gr, gt, gb = ghosts
    if left == "periodic":
        El = E[..., -1:]
    elif gl is not None:
        El = gl
    else:
        El = E[..., :1]
    if right == "periodic":
        Er = E[..., :1]
    elif gr is not None:
        Er = gr
    else:
        Er = E[..., -1:]
    if top == "periodic":
        Et = E[..., -1:, :]
    elif gt is not None:
        Et = gt
    else:
        Et = E[..., :1, :]
    if bottom == "periodic":
        Eb = E[..., :1, :]
    elif gb is not None:
        Eb = gb
    else:
        Eb = E[..., -1:, :]
    return tf.concat([El, E, Er], axis=-1), tf.concat([Et, E, Eb], axis=-2)
