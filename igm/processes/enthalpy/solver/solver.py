#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

from typing import Optional

import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State

from ..utils.fields import reset_ice_free_enthalpy
from .drainage import update_drainage
from .horizontal import update_horizontal
from .vertical import update_vertical


def update_enthalpy(
    cfg: DictConfig,
    state: State,
    strain_heat: tf.Tensor,
    friction_heat: tf.Tensor,
    E_pmp: tf.Tensor,
    E_s: tf.Tensor,
    ocean: tf.Tensor,
    E_shelf: tf.Tensor,
    w: tf.Tensor,
    margin: tf.Tensor,
    x_mask: Optional[tf.Tensor],
    y_mask: Optional[tf.Tensor],
) -> None:
    """
    Update the enthalpy field over a time step.

    Performs the complete enthalpy evolution including horizontal advection
    (explicit), vertical advection-diffusion (implicit), and water drainage.

    Args:
        strain_heat: Volumetric strain heating rate (W m^-3).
        friction_heat: Areal frictional heating rate at the bed (W m^-2).
        E_pmp: Pressure melting point enthalpy (J kg^-1).
        E_s: Surface enthalpy boundary condition (J kg^-1).
        ocean: Columns in contact with the ocean (floating ice, ice-free ocean).
        E_shelf: Basal enthalpy of these columns (J kg^-1).
        w: Velocity relative to the thermal levels (m yr^-1).
        margin: Columns without advection or strain heating.
        x_mask: Active x faces, or None for an unconstrained domain.
        y_mask: Active y faces, or None for an unconstrained domain.

    Updates state.E (J kg^-1) and state.basal_melt_rate (m ice yr^-1), which
    is 0 in contact with the ocean (the water drained there is discarded).
    """
    # Horizontal advection (explicit)
    update_horizontal(cfg, state, margin, x_mask, y_mask)

    # Vertical advection-diffusion (implicit)
    update_vertical(
        cfg,
        state,
        strain_heat,
        friction_heat,
        E_pmp,
        E_s,
        ocean,
        E_shelf,
        w,
        margin,
    )

    # Drainage
    update_drainage(cfg, state, E_pmp)

    # Prevent refreezing if needed
    allow_basal_refreezing = cfg.processes.enthalpy.solver.allow_basal_refreezing
    if not allow_basal_refreezing:
        state.basal_melt_rate = tf.maximum(state.basal_melt_rate, 0.0)

    # Reset ice-free columns to the bounded surface enthalpy for future advance
    ice_free = state.thk <= 0.0
    reset_ice_free_enthalpy(cfg, state, E_s, ice_free)

    # Floating melt comes from bmb; an ice-free column has no basal melt.
    state.basal_melt_rate = tf.where(ocean | ice_free, 0.0, state.basal_melt_rate)
