#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Temperature at the top of the bedrock.

The top of the bedrock takes the temperature of what lies on it:
the base of the ice under grounded ice, the ground surface where there is no
ice, and the sea floor under floating ice and open ocean. The sea floor is at
the pressure-melting point of the water column above it.
"""

from typing import Tuple

import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State
from igm.processes.enthalpy.temperature import compute_pmp
from igm.processes.enthalpy.temperature.utils import compute_T_tf
from igm.processes.thk.masks import compute_grounded_mask, no_ocean_like


def compute_ice_base_temperature(cfg: DictConfig, state: State) -> tf.Tensor:
    """Temperature at the base of the ice (K), from the enthalpy."""
    cfg_thermal = cfg.processes.enthalpy.thermal
    E_pmp, _ = compute_pmp(cfg, state)
    return compute_T_tf(state.E[0], E_pmp[0], cfg_thermal.T_ref, cfg_thermal.c_ice)


def compute_top(cfg: DictConfig, state: State) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Columns coupled to the ice, and temperature at the top of the bedrock.

    Returns:
        The bool mask of the columns under grounded ice, whose top temperature
        is that of the ice base, and the top temperature of all columns (K).
    """
    cfg_physics = cfg.processes.iceflow.physics
    cfg_thermal = cfg.processes.enthalpy.thermal
    cfg_surface = cfg.processes.bedrock_temperature.surface

    water_level = getattr(state, "water_level", None)
    if water_level is None:
        water_level = no_ocean_like(state.thk)

    rho_ratio = cfg_physics.water_density / cfg_physics.ice_density
    grounded = compute_grounded_mask(state.thk, state.topg, water_level, rho_ratio)
    coupled = grounded & (state.thk > cfg_physics.thr_ice_thk)

    T_ice = compute_ice_base_temperature(cfg, state)

    T_ground = (
        tf.reduce_mean(state.air_temp, axis=0)
        + cfg_surface.T_offset
        + cfg_thermal.T_pmp_ref
    )

    water_depth = tf.maximum(water_level - state.topg, 0.0)
    T_seafloor = (
        cfg_thermal.T_pmp_ref
        - cfg_thermal.beta * cfg_physics.water_density * cfg_physics.gravity_cst * water_depth
    )

    T_top = tf.where(coupled, T_ice, tf.where(grounded, T_ground, T_seafloor))
    return coupled, T_top
