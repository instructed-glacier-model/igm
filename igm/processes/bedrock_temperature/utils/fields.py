#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

from types import SimpleNamespace
from typing import Tuple

import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State
from igm.processes.iceflow.discretization.vertical.utils import compute_zeta


def compute_grid(cfg: DictConfig) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Compute the level elevations (m, <= 0, bottom first) and spacings of the bedrock.

    The levels follow the stretched grid of the ice (``compute_zeta``),
    measured downwards from the top of the bedrock, so they are finer near it.
    """
    cfg_numerics = cfg.processes.bedrock_temperature.numerics

    Nz = cfg_numerics.Nz
    depth = cfg_numerics.depth
    vert_spacing = cfg_numerics.vert_spacing

    depth_fraction = compute_zeta(Nz, 1.0 / vert_spacing)
    z = -depth * tf.reverse(depth_fraction, axis=[0])
    dz = (z[1:] - z[:-1])[:, None, None]
    return z, dz


def initialize_bedrock_fields(cfg: DictConfig, state: State) -> None:
    """
    Initialize the bedrock grid, the geothermal flux and a restart temperature.

    Sets state.bedrock_temperature, with the level elevations z (m), the level
    spacings dz (m), the temperature theta minus T_pmp_ref (K), the step
    pending completion and the heat flux leaving the top (W m^-2); theta stays
    None without restart, until the first update.

    The flux read as input is the geothermal flux (state.geothermal_heat_flux);
    from now on state.basal_heat_flux is the flux at the top of the bedrock.
    """
    T_pmp_ref = cfg.processes.enthalpy.thermal.T_pmp_ref
    basal_heat_flux_ref = cfg.processes.enthalpy.thermal.basal_heat_flux_ref

    # Fields given as input (T_bedrock for a restart)
    has_T_bedrock = hasattr(state, "T_bedrock")
    has_geothermal_heat_flux = hasattr(state, "geothermal_heat_flux")
    has_basal_heat_flux = hasattr(state, "basal_heat_flux")
    has_bedrock_heat_flux = hasattr(state, "bedrock_heat_flux")

    z, dz = compute_grid(cfg)
    bedrock = SimpleNamespace(z=z, dz=dz, theta=None, pending=None, heat_flux_top=None)
    state.bedrock_temperature = bedrock

    # Geothermal flux: given, else the basal heat flux given, else the default
    if not has_geothermal_heat_flux:
        if has_basal_heat_flux:
            state.geothermal_heat_flux = tf.identity(state.basal_heat_flux)
        else:
            state.geothermal_heat_flux = basal_heat_flux_ref * tf.ones_like(state.thk)
    state.basal_heat_flux = tf.identity(state.geothermal_heat_flux)

    # Restart from a bedrock temperature read as input (K)
    if has_T_bedrock:
        bedrock.theta = state.T_bedrock - T_pmp_ref

        # The saved top flux, else that of the profile (without the top half volume)
        if has_bedrock_heat_flux:
            bedrock.heat_flux_top = tf.identity(state.bedrock_heat_flux)
        else:
            bedrock.heat_flux_top = compute_top_flux_from_profile(cfg, bedrock)

        # The ice base receives the top flux until the first bedrock step
        state.basal_heat_flux = bedrock.heat_flux_top


def initialize_profile(cfg: DictConfig, state: State, T_top: tf.Tensor) -> None:
    """
    Initialize the steady bedrock profile, without restart.

    The temperature is linear in depth, from the top temperature (K) and the
    geothermal flux, and the top flux is that of the profile.
    """
    T_pmp_ref = cfg.processes.enthalpy.thermal.T_pmp_ref
    k_bedrock = cfg.processes.bedrock_temperature.thermal.k_bedrock

    bedrock = state.bedrock_temperature
    depth = -bedrock.z[:, None, None]
    theta_top = T_top - T_pmp_ref
    bedrock.theta = (
        theta_top[None] + state.geothermal_heat_flux[None] * depth / k_bedrock
    )
    bedrock.heat_flux_top = compute_top_flux_from_profile(cfg, bedrock)


def compute_top_flux_from_profile(
    cfg: DictConfig, bedrock: SimpleNamespace
) -> tf.Tensor:
    """Compute the heat flux conducted out of the top of the profile (W m^-2)."""
    k_bedrock = cfg.processes.bedrock_temperature.thermal.k_bedrock

    return k_bedrock * (bedrock.theta[-2] - bedrock.theta[-1]) / bedrock.dz[-1]
