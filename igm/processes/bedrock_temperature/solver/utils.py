#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Implicit heat conduction in a bedrock column.

The column has levels k = 0 (bottom) to N-1 (top), spacings dz_k between the
levels k and k+1, and a vertex-centred finite-volume discretisation with
implicit Euler in time:

    C_k (T_k - T_k^n) = g_k (T_{k+1} - T_k) - g_{k-1} (T_k - T_{k-1}),

with C_k = rho c w_k / dt (w_k the width of the control volume of level k) and
g_k = k / dz_k. The geothermal flux enters the bottom volume, and the top
level has a prescribed temperature T_top.

The step is solved for the temperature change dT = T - T^n, whose rounding
errors scale with dT rather than with T. The top temperature is not known
when the ice above is solved together with the bedrock, and dT is affine in it:

    dT = dT0 + (T_top - T_top^n) * T1,

where dT0 solves the step with the top kept at T_top^n, and T1 the step
without heat sources and a unit change at the top (a single column, as all
columns share the matrix). The heat flux leaving the top of the bedrock is the
energy balance of the column, the geothermal flux G minus the heat stored,

    G0 = G - sum_k C_k dT_k = flux_ref - conductance * (T_top - T_ref),

so that the heat content of the bedrock changes by exactly (G - G0) * dt.

Both systems are solved with the Thomas solver of igm.utils.math, compiled
here with XLA: its per-level loops would otherwise run as many small
operations (about 20 times slower).
"""

from typing import Tuple

import tensorflow as tf

from igm.utils.math.tridiagonal import solve_tridiagonal_thomas


def control_volumes(dz: tf.Tensor) -> tf.Tensor:
    """Widths of the control volumes of the levels (m), shape (N, 1, 1)."""
    return tf.concat([0.5 * dz[:1], 0.5 * (dz[:-1] + dz[1:]), 0.5 * dz[-1:]], axis=0)


def heat_content(T: tf.Tensor, dz: tf.Tensor, rho_c: float) -> tf.Tensor:
    """Heat content of the columns relative to T = 0 (J m^-2)."""
    return rho_c * tf.reduce_sum(control_volumes(dz) * T, axis=0)


@tf.function(jit_compile=True)
def solve_column(
    T: tf.Tensor,
    geothermal_heat_flux: tf.Tensor,
    T_ref: tf.Tensor,
    dz: tf.Tensor,
    dt: tf.Tensor,
    k: float,
    rho_c: float,
) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
    """
    Solve a time step of the bedrock columns for any top temperature.

    Args:
        T: Temperature at the start of the step, (N, ny, nx), bottom first.
        geothermal_heat_flux: Heat flux into the bottom of the column (W m^-2).
        T_ref: Top temperature about which the top flux is expressed.
        dz: Level spacings (m), (N-1, 1, 1).
        dt: Time step (s).
        k: Thermal conductivity (W m^-1 K^-1).
        rho_c: Volumetric heat capacity (J m^-3 K^-1).

    Returns:
        dT0 (N, ny, nx) and T1 (N, 1, 1), the temperature change over the step
        being dT0 + (T_top - T[-1]) * T1, the heat flux leaving the top if
        T_top = T_ref (W m^-2), and the conductance (W m^-2 K^-1, >= 0) by
        which it decreases as T_top rises:
        G0 = flux_ref - conductance * (T_top - T_ref).
    """
    C = rho_c * control_volumes(dz) / dt
    g = k / dz
    zero = tf.zeros_like(g[:1])
    one = tf.ones_like(g[:1])

    # Conduction rows from the bottom, and the change of the top in the top row
    L = tf.concat([-g[:-1], zero], axis=0)
    M = tf.concat([zero, g], axis=0) + tf.concat([g, zero], axis=0) + C
    M = tf.concat([M[:-1], one], axis=0)
    U = -g

    # Heat received by each level at the start of the step (W m^-2)
    q = g * (T[1:] - T[:-1])
    q_zero = tf.zeros_like(q[:1])
    R0 = tf.concat([q, q_zero], axis=0) - tf.concat([q_zero, q], axis=0)
    R0 = tf.concat([R0[:1] + geothermal_heat_flux, R0[1:-1], q_zero], axis=0)
    R1 = tf.concat([tf.zeros_like(C[:-1]), one], axis=0)

    dT0 = solve_tridiagonal_thomas(L, M, U, R0)
    T1 = solve_tridiagonal_thomas(L, M, U, R1)

    # Geothermal flux minus the heat stored in the column
    conductance = tf.reduce_sum(C * T1, axis=0)
    flux_ref = (
        geothermal_heat_flux
        - tf.reduce_sum(C * dT0, axis=0)
        - conductance * (T_ref - T[-1])
    )

    return dT0, T1, flux_ref, conductance


def compute_end_temperature(
    T: tf.Tensor, dT0: tf.Tensor, T1: tf.Tensor, T_top: tf.Tensor
) -> tf.Tensor:
    """Temperature at the end of the step (N, ny, nx), given the top temperature."""
    return T + dT0 + (T_top - T[-1])[None] * T1
