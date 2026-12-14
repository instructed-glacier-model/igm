#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Heat conduction in the bedrock below the ice.

The enthalpy module takes the heat flux at the base of the ice from
``state.basal_heat_flux``. Without this module that field is the geothermal
flux. With it, the geothermal flux (``state.geothermal_heat_flux``) is applied at
the bottom of a bedrock layer in which the heat equation is solved, column by
column, and ``state.basal_heat_flux`` becomes the flux leaving the top of the
bedrock: the bedrock stores and releases heat as the temperature above it
changes.

List ``bedrock_temperature`` before ``enthalpy`` in the processes. Each update

  1. completes the previous step, now that the enthalpy module has given the
     temperature at the ice base at the end of it;
  2. eliminates the bedrock levels for the new step, and gives the enthalpy
     module the basal heat flux as a linear function of the basal temperature,
         flux = basal_heat_flux
              - basal_heat_flux_conductance * (T_base - basal_heat_flux_T_ref),
     which the enthalpy module applies as a Robin condition. Ice and bedrock
     are then solved as one system, stable for any time step.

Temperatures are held internally relative to T_pmp_ref, which keeps single
precision accurate enough for the small temperature differences that make up
the flux; ``state.T_bedrock`` is in K, bottom level first.
"""

import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State
from igm.processes.enthalpy.enthalpy import vertical_update_dt

from .column import back_substitute, forward_sweep, heat_content
from .top import compute_ice_base_temperature, compute_top

SPY = 31556926.0


class BedrockTemperature:
    """Grid, temperature and pending step of the bedrock thermal layer."""

    z: tf.Tensor  # level elevations relative to the top of the bedrock (m), (N,)
    dz: tf.Tensor  # level spacings (m), (N-1, 1, 1)
    theta: tf.Tensor = None  # temperature minus T_pmp_ref (K), (N, ny, nx)
    pending: dict = None  # step eliminated but not yet back-substituted
    heat_flux_top: tf.Tensor = None  # flux that left the top in the last step (W m^-2)


def compute_grid(cfg: DictConfig):
    """Level elevations (m, <= 0, bottom first) and spacings of the bedrock."""
    cfg_numerics = cfg.processes.bedrock_temperature.numerics
    slope = 1.0 / cfg_numerics.vert_spacing
    xi = tf.linspace(1.0, 0.0, cfg_numerics.Nz)
    z = -cfg_numerics.depth * (slope * xi + (1.0 - slope) * xi**2)
    dz = (z[1:] - z[:-1])[:, None, None]
    return z, dz


def initialize(cfg: DictConfig, state: State) -> None:
    """Set up the bedrock grid and the geothermal flux at its bottom."""
    if "enthalpy" not in cfg.processes:
        raise ValueError(
            "The 'enthalpy' module is required for the 'bedrock_temperature' module."
        )
    if hasattr(state, "tlast_vertical_update"):
        raise ValueError(
            "Place 'bedrock_temperature' before 'enthalpy' in the process list."
        )
    cfg_bedrock = cfg.processes.bedrock_temperature
    if cfg_bedrock.numerics.Nz < 3:
        raise ValueError("bedrock_temperature.numerics.Nz must be at least 3.")

    bedrock = BedrockTemperature()
    bedrock.z, bedrock.dz = compute_grid(cfg)
    state.bedrock_temperature = bedrock

    # The flux read as input is the geothermal flux; from now on
    # state.basal_heat_flux is the flux at the top of the bedrock.
    if not hasattr(state, "geothermal_heat_flux"):
        if hasattr(state, "basal_heat_flux"):
            state.geothermal_heat_flux = tf.identity(state.basal_heat_flux)
        else:
            flux_ref = cfg.processes.enthalpy.thermal.basal_heat_flux_ref
            state.geothermal_heat_flux = flux_ref * tf.ones_like(state.thk)
    state.basal_heat_flux = tf.identity(state.geothermal_heat_flux)

    # Restart from a bedrock temperature read as input (K)
    if hasattr(state, "T_bedrock"):
        bedrock.theta = state.T_bedrock - cfg.processes.enthalpy.thermal.T_pmp_ref


def _bootstrap(cfg: DictConfig, state: State) -> None:
    """Steady profile: linear in depth, from the top temperature and the geothermal flux."""
    bedrock = state.bedrock_temperature
    cfg_thermal = cfg.processes.enthalpy.thermal
    k = cfg.processes.bedrock_temperature.thermal.k_bedrock

    _, T_top = compute_top(cfg, state)
    depth = -bedrock.z[:, None, None]
    theta_top = T_top - cfg_thermal.T_pmp_ref
    bedrock.theta = theta_top[None] + state.geothermal_heat_flux[None] * depth / k


def _evaluate(cfg: DictConfig, state: State):
    """Bedrock temperature and top flux of the pending step, from the current ice base."""
    pending = state.bedrock_temperature.pending
    T_pmp_ref = cfg.processes.enthalpy.thermal.T_pmp_ref

    theta_ice = compute_ice_base_temperature(cfg, state) - T_pmp_ref
    theta_top = tf.where(pending["coupled"], theta_ice, pending["theta_ref"])

    theta = back_substitute(pending["p"], pending["s"], theta_top)
    heat_flux_top = pending["flux_ref"] - pending["conductance"] * (
        theta_top - pending["theta_ref"]
    )
    return theta, heat_flux_top


def _complete(cfg: DictConfig, state: State) -> None:
    bedrock = state.bedrock_temperature
    bedrock.theta, bedrock.heat_flux_top = _evaluate(cfg, state)
    bedrock.pending = None


def _prepare(cfg: DictConfig, state: State, dt: tf.Tensor) -> None:
    bedrock = state.bedrock_temperature
    cfg_bedrock = cfg.processes.bedrock_temperature
    cfg_thermal = cfg_bedrock.thermal
    T_pmp_ref = cfg.processes.enthalpy.thermal.T_pmp_ref

    coupled, T_top = compute_top(cfg, state)
    theta_ref = T_top - T_pmp_ref

    p, s, flux_ref, conductance = forward_sweep(
        bedrock.theta,
        state.geothermal_heat_flux,
        theta_ref,
        bedrock.dz,
        dt * SPY,
        cfg_thermal.k_bedrock,
        cfg_thermal.bedrock_density * cfg_thermal.c_bedrock,
    )
    bedrock.pending = dict(
        p=p,
        s=s,
        coupled=coupled,
        theta_ref=theta_ref,
        flux_ref=flux_ref,
        conductance=conductance,
    )

    # Until the step is completed: the bedrock temperature if the ice base stays as it is
    state.T_bedrock = back_substitute(p, s, theta_ref) + T_pmp_ref

    state.basal_heat_flux = flux_ref
    state.basal_heat_flux_conductance = tf.where(coupled, conductance, 0.0)
    state.basal_heat_flux_T_ref = T_top


def update(cfg: DictConfig, state: State) -> None:
    """Advance the bedrock temperature and update the basal heat flux of the ice."""
    if hasattr(state, "logger"):
        state.logger.info(f"Update BEDROCK_TEMPERATURE at time: {state.t.numpy()}")

    if not hasattr(state, "E"):
        raise ValueError(
            "bedrock_temperature needs state.E: add the 'enthalpy' module."
        )

    bedrock = state.bedrock_temperature

    if bedrock.theta is None:
        _bootstrap(cfg, state)

    if bedrock.pending is not None:
        _complete(cfg, state)

    # Same step as the vertical update of the enthalpy, when it is due
    dt = vertical_update_dt(cfg, state)
    if dt is not None and float(dt) > 0.0:
        _prepare(cfg, state, dt)


def finalize(cfg: DictConfig, state: State) -> None:
    pass


def compute_diagnostics(cfg: DictConfig, state: State, requested=None) -> None:
    """Bedrock temperature (K) and heat flux at its top (W m^-2) at the end of the step."""
    bedrock = state.bedrock_temperature
    if bedrock.pending is not None:
        theta, heat_flux_top = _evaluate(cfg, state)
    else:
        theta, heat_flux_top = bedrock.theta, bedrock.heat_flux_top
    if theta is None:
        return

    computed = {
        "T_bedrock": theta + cfg.processes.enthalpy.thermal.T_pmp_ref,
        "bedrock_heat_flux": heat_flux_top,
    }
    for var in requested if requested is not None else computed:
        if computed[var] is not None:
            setattr(state, var, computed[var])


def compute_heat_content(cfg: DictConfig, state: State) -> tf.Tensor:
    """Heat content of the bedrock columns relative to T_pmp_ref (J m^-2)."""
    cfg_thermal = cfg.processes.bedrock_temperature.thermal
    bedrock = state.bedrock_temperature
    return heat_content(
        bedrock.theta, bedrock.dz, cfg_thermal.bedrock_density * cfg_thermal.c_bedrock
    )
