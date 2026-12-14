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
from igm.processes.enthalpy.temperature.utils import compute_pmp_tf, compute_T_tf
from igm.processes.thk.masks import compute_grounded_mask, no_ocean_like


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


@tf.function
def compute_top_tf(
    E_base: tf.Tensor,
    thk: tf.Tensor,
    topg: tf.Tensor,
    water_level: tf.Tensor,
    air_temp: tf.Tensor,
    depth_base: tf.Tensor,
    rho_ice: float,
    rho_water: float,
    g: float,
    thr_ice_thk: float,
    beta: float,
    c_ice: float,
    T_pmp_ref: float,
    T_ref: float,
    T_offset: float,
) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """
    TensorFlow function to compute the temperatures at the ice base and bedrock top.

    Args:
        E_base: Enthalpy at the base of the ice (J kg^-1).
        thk: Ice thickness (m).
        topg: Bed elevation (m).
        water_level: Water level (m).
        air_temp: Monthly air temperature (°C), (12, ny, nx).
        depth_base: Depth of the ice base relative to the ice thickness (-).
        rho_ice: Ice density (kg m^-3).
        rho_water: Water density (kg m^-3).
        g: Gravitational acceleration (m s^-2).
        thr_ice_thk: Ice thickness below which the bedrock is not coupled (m).
        beta: Clausius-Clapeyron constant (K Pa^-1).
        c_ice: Specific heat capacity of ice (J kg^-1 K^-1).
        T_pmp_ref: Reference pressure melting point temperature (K).
        T_ref: Reference temperature (K).
        T_offset: Ice-free ground minus mean air temperature (K).

    Returns:
        Tuple of the temperature at the base of the ice (K), the bool mask of
        the columns under grounded ice, and the top temperature (K).
    """
    _, E_pmp_base = compute_pmp_tf(
        rho_ice, g, depth_base * thk, beta, c_ice, T_pmp_ref, T_ref
    )
    T_ice = compute_T_tf(E_base, E_pmp_base, T_ref, c_ice)

    grounded = compute_grounded_mask(thk, topg, water_level, rho_water / rho_ice)
    coupled = grounded & (thk > thr_ice_thk)

    T_ground = tf.reduce_mean(air_temp, axis=0) + T_offset + T_pmp_ref

    water_depth = tf.maximum(water_level - topg, 0.0)
    T_seafloor, _ = compute_pmp_tf(
        rho_water, g, water_depth, beta, c_ice, T_pmp_ref, T_ref
    )

    T_top = tf.where(coupled, T_ice, tf.where(grounded, T_ground, T_seafloor))
    return T_ice, coupled, T_top
