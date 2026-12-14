#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Implicit heat conduction in a bedrock column, eliminated from the bottom up.

The column has levels k = 0 (bottom) to N-1 (top), spacings dz_k between the
levels k and k+1, and a vertex-centred finite-volume discretisation with
implicit Euler in time:

    C_k (T_k - T_k^n) = g_k (T_{k+1} - T_k) - g_{k-1} (T_k - T_{k-1}),

with C_k = rho c w_k / dt (w_k the width of the control volume of level k) and
g_k = k / dz_k. The geothermal flux enters the bottom volume, and the top
level has a prescribed temperature T_top.

The top temperature is not known when the ice above is solved together with
the bedrock, so the solve is split in two. The forward sweep eliminates the
levels from the bottom up, T_k = p_k + s_k T_{k+1}, and yields the heat flux
leaving the top of the bedrock as an affine function of T_top:

    G0 = flux_ref - conductance * (T_top - T_ref).

This flux is the energy balance of the column (it includes the heat stored in
the top half volume), so that the heat content of the bedrock changes by
exactly (geothermal flux - G0) * dt. The back-substitution then gives the
temperature once T_top is known.

Both are compiled with XLA, which unrolls the per-level loops instead of
running a few hundred eager operations, and keeps the energy balance as exact
as in eager mode (a plain tf.function graph rewrites the arithmetic and loses
a factor of about 5 in float32).
"""

from typing import Tuple

import tensorflow as tf


def control_volumes(dz: tf.Tensor) -> tf.Tensor:
    """Widths of the control volumes of the levels (m), shape (N, 1, 1)."""
    return tf.concat([0.5 * dz[:1], 0.5 * (dz[:-1] + dz[1:]), 0.5 * dz[-1:]], axis=0)


def heat_content(T: tf.Tensor, dz: tf.Tensor, rho_c: float) -> tf.Tensor:
    """Heat content of the columns relative to T = 0 (J m^-2)."""
    return rho_c * tf.reduce_sum(control_volumes(dz) * T, axis=0)


@tf.function(jit_compile=True)
def forward_sweep(
    T: tf.Tensor,
    geothermal_heat_flux: tf.Tensor,
    T_ref: tf.Tensor,
    dz: tf.Tensor,
    dt: tf.Tensor,
    k: float,
    rho_c: float,
) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
    """
    Eliminate the bedrock levels from the bottom up over a time step.

    Args:
        T: Temperature at the start of the step, (N, ny, nx), bottom first.
        geothermal_heat_flux: Heat flux into the bottom of the column (W m^-2).
        T_ref: Top temperature about which the top flux is expressed.
        dz: Level spacings (m), (N-1, 1, 1).
        dt: Time step (s).
        k: Thermal conductivity (W m^-1 K^-1).
        rho_c: Volumetric heat capacity (J m^-3 K^-1).

    Returns:
        p (N-1, ny, nx) and s (N-1, 1, 1) such that T_k = p_k + s_k T_{k+1},
        the heat flux leaving the top if T_top = T_ref (W m^-2), and the
        conductance (W m^-2 K^-1, >= 0) by which it decreases as T_top rises:
        G0 = flux_ref - conductance * (T_top - T_ref).
    """
    C = tf.unstack(rho_c * control_volumes(dz) / dt, axis=0)
    g = tf.unstack(k / dz, axis=0)
    T_old = tf.unstack(T, axis=0)
    n = len(T_old)

    d = C[0] + g[0]
    p = [(C[0] * T_old[0] + geothermal_heat_flux) / d]
    s = [g[0] / d]
    for i in range(1, n - 1):
        d = C[i] + g[i] + g[i - 1] * (1.0 - s[i - 1])
        p.append((C[i] * T_old[i] + g[i - 1] * p[i - 1]) / d)
        s.append(g[i] / d)

    # Conduction through the last interval, minus the heat stored in the top
    # half volume, with T_{N-2} = p + s T_top
    flux_ref = g[-1] * (p[-1] - (1.0 - s[-1]) * T_ref) - C[-1] * (T_ref - T_old[-1])
    conductance = g[-1] * (1.0 - s[-1]) + C[-1]

    return tf.stack(p, axis=0), tf.stack(s, axis=0), flux_ref, conductance


@tf.function(jit_compile=True)
def back_substitute(p: tf.Tensor, s: tf.Tensor, T_top: tf.Tensor) -> tf.Tensor:
    """Temperature of the column (N, ny, nx) given that of its top level."""
    p = tf.unstack(p, axis=0)
    s = tf.unstack(s, axis=0)
    T = [T_top]
    for i in range(len(p) - 1, -1, -1):
        T.append(p[i] + s[i] * T[-1])
    return tf.stack(T[::-1], axis=0)
