#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Pure operators for ice transport relative to thermal levels."""

from typing import Optional, Tuple

import tensorflow as tf

from igm.processes.thk.boundary import BoundaryConditions
from igm.utils.grad.compute_divflux_slope_limiter import divflux_slope_limiter


def thermal_velocity(
    divQ: tf.Tensor,
    zeta: tf.Tensor,
    source: Optional[tf.Tensor],
    melt: tf.Tensor,
) -> tf.Tensor:
    """Return the velocity across thermal levels, w_thermal = H Dζ/Dt.

    With ζ = (z - b) / H, ice-base elevation b and thickness H,

        w_thermal = W - b_t - u b_x - v b_y
                    - ζ (H_t + u H_x + v H_y).

    Physical W includes vertical motion along sloping or moving thermal
    levels. The enthalpy equation uses horizontal derivatives at constant ζ,
    so its vertical advection needs the velocity crossing those levels.

    Let Q(ζ) = H ∫_0^ζ (u, v) dξ and D(ζ) = ∇·Q(ζ) (divQ), with
    divergence at constant ζ. S is the source applied by thickness transport
    and M the basal melt correction (positive for melt). The modes give

        fixed:     w_thermal = -D(ζ) - M,
        evolving:  w_thermal = ζ D(1) - D(ζ) - ζ S - M.

    The evolving expression uses the shear flux Q(ζ) - ζ Q(1). The accepted
    mean flux cancels against the motion of the thermal grid, so the
    thickness backend's mean flux is not needed here.

    source=None selects fixed geometry; a zero source still selects evolving
    geometry. The caller selects M according to correct_w_for_melt.
    """
    z = zeta[:, None, None]
    if source is None:
        return -divQ - melt[None]
    return z * divQ[-1][None] - divQ - z * source[None] - melt[None]


def layer_flux_divergence(
    IU: tf.Tensor,
    IV: tf.Tensor,
    zeta: tf.Tensor,
    thk: tf.Tensor,
    dx: tf.Tensor,
    boundaries: BoundaryConditions = BoundaryConditions("zero", "zero", "zero", "zero"),
    x_face_mask: Optional[tf.Tensor] = None,
    y_face_mask: Optional[tf.Tensor] = None,
    ghosts: Tuple[Optional[tf.Tensor], ...] = (None, None, None, None),
) -> tf.Tensor:
    """Divergence of the ice flux below each level ζ_k, ∇·Q_k with
    Q_k = H ∫_0^{ζ_k} u dζ (m^2 yr^-1), 0 at the bed (ζ_0 = 0).

    Use fixed first-order upwind fluxes for layer thickness ζ_k H and its
    mean velocity ∫_0^{ζ_k} u dζ / ζ_k. All layers are evaluated in one batch.
    Thickness owns the accepted whole-column transport; its reconstruction
    and time-stepping scheme do not change this thermal operator.

    Args:
        IU, IV: ∫_0^{ζ_k} u dζ and ∫_0^{ζ_k} v dζ (m yr^-1), shape (Nz, ny, nx).
        zeta: Levels ζ_k, shape (Nz,), from ζ_0 = 0.
        thk: Ice thickness H (m) that the flux moves.
        dx: Horizontal grid spacing (m).
        boundaries: Resolved left/right/top/bottom domain boundary modes.
        x_face_mask, y_face_mask: Active faces; None leaves that axis unrestricted.
        ghosts: Exterior thickness at prescribed inflow sides, or None.

    Returns:
        ∇·Q_k (m yr^-1), shape (Nz, ny, nx).
    """
    zeta = tf.reshape(zeta, [-1, 1, 1])[1:]
    left, right, top, bottom = boundaries
    layer_ghosts = tuple(None if ghost is None else zeta * ghost for ghost in ghosts)
    # Piecewise-constant upwind states have no time-centering correction.
    divergence = divflux_slope_limiter(
        IU[1:] / zeta,
        IV[1:] / zeta,
        zeta * thk,
        dx,
        dx,
        tf.zeros_like(dx),
        "godunov",
        x_face_mask=x_face_mask,
        y_face_mask=y_face_mask,
        left_symmetric=left == "symmetric",
        right_symmetric=right == "symmetric",
        top_symmetric=top == "symmetric",
        bottom_symmetric=bottom == "symmetric",
        left_ghost=layer_ghosts[0],
        right_ghost=layer_ghosts[1],
        top_ghost=layer_ghosts[2],
        bottom_ghost=layer_ghosts[3],
        periodic_x=left == "periodic",
        periodic_y=top == "periodic",
    )  # scalar dx, as in the thk module

    return tf.concat([tf.zeros_like(thk)[None], divergence], axis=0)
