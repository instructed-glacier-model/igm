#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

from typing import Optional

import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State

from .utils import compute_advection_upwind


def update_horizontal(
    cfg: DictConfig,
    state: State,
    margin: tf.Tensor,
    x_mask: Optional[tf.Tensor],
    y_mask: Optional[tf.Tensor],
) -> None:
    """First-order horizontal advection along thermal levels.

    Use classical upwinding with thickness's boundaries and active faces.
    Advection is excluded in ice-free columns and next to thin ice.

    The caller supplies the margin and face masks from the geometry update.
    """
    V_U_to_E = state.iceflow.discr_v.enthalpy.V_U_to_E
    geometry = state.enthalpy_geometry

    # Apply horizontal advection outside the thermal margin
    state.E -= state.dt * compute_advection_upwind(
        state.U,
        state.V,
        V_U_to_E,
        state.E,
        state.dx,
        geometry.options["boundaries"],
        x_mask,
        y_mask,
        geometry.inflow,
        margin,
    )
