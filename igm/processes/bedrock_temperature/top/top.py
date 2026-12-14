#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Temperature at the top of the bedrock.

The top of the bedrock takes the temperature of what lies on it:
the base of the ice under grounded ice, the ground surface where there is no
ice, and the sea floor under floating ice and open ocean. The sea floor is at
the pressure-melting point of the water column above it. The columns in
contact with the ocean are those of the enthalpy module (same grounded mask).
"""

from typing import Tuple

import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State
from igm.processes.thk.masks import no_ocean_like

from .utils import compute_top_tf


def compute_top(
    cfg: DictConfig, state: State
) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """
    Compute the temperatures at the base of the ice and the top of the bedrock.

    Returns the temperature at the base of the ice (K), the bool mask of the
    columns under grounded ice, whose top temperature is that of the ice base,
    and the top temperature of all columns (K).
    """
    cfg_physics = cfg.processes.iceflow.physics
    cfg_thermal = cfg.processes.enthalpy.thermal

    rho_ice = cfg_physics.ice_density
    rho_water = cfg_physics.water_density
    g = cfg_physics.gravity_cst
    thr_ice_thk = cfg_physics.thr_ice_thk

    beta = cfg_thermal.beta
    c_ice = cfg_thermal.c_ice
    T_pmp_ref = cfg_thermal.T_pmp_ref
    T_ref = cfg_thermal.T_ref

    T_offset = cfg.processes.bedrock_temperature.surface.T_offset

    water_level = getattr(state, "water_level", None)
    if water_level is None:
        water_level = no_ocean_like(state.thk)

    depth_base = state.iceflow.discr_v.enthalpy.depth[0]

    return compute_top_tf(
        state.E[0],
        state.thk,
        state.topg,
        water_level,
        state.air_temp,
        depth_base,
        rho_ice,
        rho_water,
        g,
        thr_ice_thk,
        beta,
        c_ice,
        T_pmp_ref,
        T_ref,
        T_offset,
    )
