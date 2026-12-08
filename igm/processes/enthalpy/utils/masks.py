#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Column masks for enthalpy transport and strain heating."""

import tensorflow as tf

from igm.processes.thk.boundary import BoundaryConditions


def enthalpy_margin_mask(
    thk_prev: tf.Tensor, thk: tf.Tensor, limit: float, boundaries: BoundaryConditions
) -> tf.Tensor:
    """Exclude empty columns and columns with a thin neighbour among eight.

    The minimum preserves old-front and newly-filled-cell protection. Periodic
    axes wrap; non-periodic edges consider only modelled neighbours.
    """
    # Protect columns that were thin or empty on either side of the thickness step
    thk = tf.minimum(thk_prev, thk)
    thin = thk < limit

    # Wrap periodic boundaries and ignore neighbours outside non-periodic edges
    if boundaries.left == "periodic":
        thin_pad = tf.concat([thin[:, -1:], thin, thin[:, :1]], axis=1)
    else:
        thin_pad = tf.pad(thin, [[0, 0], [1, 1]])
    if boundaries.top == "periodic":
        thin_pad = tf.concat([thin_pad[-1:, :], thin_pad, thin_pad[:1, :]], axis=0)
    else:
        thin_pad = tf.pad(thin_pad, [[1, 1], [0, 0]])

    # Check the eight neighbours, excluding the column itself unless it is empty
    return (
        (thk <= 0.0)
        | thin_pad[:-2, :-2]
        | thin_pad[:-2, 1:-1]
        | thin_pad[:-2, 2:]
        | thin_pad[1:-1, :-2]
        | thin_pad[1:-1, 2:]
        | thin_pad[2:, :-2]
        | thin_pad[2:, 1:-1]
        | thin_pad[2:, 2:]
    )
