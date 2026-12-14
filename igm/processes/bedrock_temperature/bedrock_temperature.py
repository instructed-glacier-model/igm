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

List ``bedrock_temperature`` immediately before ``enthalpy`` in the processes.
Each update

  1. completes the previous step, now that the enthalpy module has given the
     temperature at the ice base at the end of it;
  2. solves the new step for any temperature at the top of the bedrock, and
     gives the enthalpy module the basal heat flux as a linear function of the
     basal temperature,
         flux = basal_heat_flux
              - basal_heat_flux_conductance * (T_base - basal_heat_flux_T_ref),
     which the enthalpy module applies as a Robin condition. Ice and bedrock
     are then solved as one system, stable for any time step.

Temperatures are held internally relative to T_pmp_ref, which keeps single
precision accurate enough for the small temperature differences that make up
the flux; ``state.T_bedrock`` is in K, bottom level first.
"""

from typing import Optional, Tuple

import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State
from igm.processes.enthalpy.enthalpy import vertical_update_dt
from igm.processes.iceflow.discretization.vertical.utils import compute_zeta

from .column import compute_end_temperature, heat_content, solve_column
from .top import compute_top

SPY = 31556926.0


class BedrockTemperature:
    """Grid, temperature and pending step of the bedrock thermal layer."""

    z: tf.Tensor  # level elevations relative to the top of the bedrock (m), (N,)
    dz: tf.Tensor  # level spacings (m), (N-1, 1, 1)
    theta: tf.Tensor = None  # temperature minus T_pmp_ref (K), (N, ny, nx)
    pending: dict = None  # step solved for any top temperature, not yet completed
    heat_flux_top: tf.Tensor = None  # top flux, last step or initial profile (W m^-2)


def compute_grid(cfg: DictConfig) -> Tuple[tf.Tensor, tf.Tensor]:
    """Level elevations (m, <= 0, bottom first) and spacings of the bedrock.

    The levels follow the stretched grid of the ice (``compute_zeta``),
    measured downwards from the top of the bedrock, so they are finer near it.
    """
    cfg_numerics = cfg.processes.bedrock_temperature.numerics
    depth_fraction = compute_zeta(cfg_numerics.Nz, 1.0 / cfg_numerics.vert_spacing)
    z = -cfg_numerics.depth * tf.reverse(depth_fraction, axis=[0])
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
            "Place 'bedrock_temperature' immediately before 'enthalpy' in the "
            "process list."
        )
    cfg_numerics = cfg.processes.bedrock_temperature.numerics
    if cfg_numerics.Nz < 3:
        raise ValueError("bedrock_temperature.numerics.Nz must be at least 3.")
    if cfg_numerics.vert_spacing < 1.0:
        raise ValueError(
            "bedrock_temperature.numerics.vert_spacing must be at least 1."
        )

    # Fields given as input (T_bedrock for a restart)
    has_T_bedrock = hasattr(state, "T_bedrock")
    has_geothermal_heat_flux = hasattr(state, "geothermal_heat_flux")
    has_basal_heat_flux = hasattr(state, "basal_heat_flux")
    has_bedrock_heat_flux = hasattr(state, "bedrock_heat_flux")

    # A saved basal_heat_flux is the top-of-bedrock flux, not the geothermal flux
    if has_T_bedrock and not has_geothermal_heat_flux:
        raise ValueError(
            "bedrock_temperature: T_bedrock is given without geothermal_heat_flux. "
            "Give both (e.g. save T_bedrock and geothermal_heat_flux for a restart): "
            "basal_heat_flux saved with this module is the flux at the top of the "
            "bedrock."
        )
    if has_T_bedrock and state.T_bedrock.shape[0] != cfg_numerics.Nz:
        raise ValueError(
            f"bedrock_temperature: T_bedrock has {state.T_bedrock.shape[0]} levels, "
            f"but numerics.Nz is {cfg_numerics.Nz}."
        )

    bedrock = BedrockTemperature()
    bedrock.z, bedrock.dz = compute_grid(cfg)
    state.bedrock_temperature = bedrock

    # The flux read as input is the geothermal flux; from now on
    # state.basal_heat_flux is the flux at the top of the bedrock.
    if not has_geothermal_heat_flux:
        if has_basal_heat_flux:
            state.geothermal_heat_flux = tf.identity(state.basal_heat_flux)
        else:
            flux_ref = cfg.processes.enthalpy.thermal.basal_heat_flux_ref
            state.geothermal_heat_flux = flux_ref * tf.ones_like(state.thk)
    state.basal_heat_flux = tf.identity(state.geothermal_heat_flux)

    # Restart from a bedrock temperature read as input (K)
    if has_T_bedrock:
        bedrock.theta = state.T_bedrock - cfg.processes.enthalpy.thermal.T_pmp_ref
        # The saved top flux, else that of the profile (without the top half volume)
        if has_bedrock_heat_flux:
            bedrock.heat_flux_top = tf.identity(state.bedrock_heat_flux)
        else:
            bedrock.heat_flux_top = _top_flux_from_profile(cfg, bedrock)
        # The ice base receives the top flux until the first bedrock step
        state.basal_heat_flux = bedrock.heat_flux_top


def _top_flux_from_profile(cfg: DictConfig, bedrock: BedrockTemperature) -> tf.Tensor:
    """Heat flux conducted out of the top of the current profile (W m^-2)."""
    k = cfg.processes.bedrock_temperature.thermal.k_bedrock
    return k * (bedrock.theta[-2] - bedrock.theta[-1]) / bedrock.dz[-1]


def _bootstrap(cfg: DictConfig, state: State, T_top: tf.Tensor) -> None:
    """Steady profile: linear in depth, from the top temperature and the geothermal flux."""
    bedrock = state.bedrock_temperature
    T_pmp_ref = cfg.processes.enthalpy.thermal.T_pmp_ref
    k = cfg.processes.bedrock_temperature.thermal.k_bedrock

    depth = -bedrock.z[:, None, None]
    theta_top = T_top - T_pmp_ref
    bedrock.theta = theta_top[None] + state.geothermal_heat_flux[None] * depth / k
    bedrock.heat_flux_top = _top_flux_from_profile(cfg, bedrock)


def _evaluate(
    cfg: DictConfig, state: State, T_ice: tf.Tensor
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Temperature and top flux of the pending step, from the ice base temperature."""
    bedrock = state.bedrock_temperature
    pending = bedrock.pending
    T_pmp_ref = cfg.processes.enthalpy.thermal.T_pmp_ref

    theta_ice = T_ice - T_pmp_ref
    theta_top = tf.where(pending["coupled"], theta_ice, pending["theta_ref"])

    theta = compute_end_temperature(
        bedrock.theta, pending["dtheta0"], pending["theta1"], theta_top
    )
    heat_flux_top = pending["flux_ref"] - pending["conductance"] * (
        theta_top - pending["theta_ref"]
    )
    return theta, heat_flux_top


def _complete(cfg: DictConfig, state: State, T_ice: tf.Tensor) -> None:
    bedrock = state.bedrock_temperature
    bedrock.theta, bedrock.heat_flux_top = _evaluate(cfg, state, T_ice)
    bedrock.pending = None


def _prepare(
    cfg: DictConfig,
    state: State,
    dt: tf.Tensor,
    coupled: tf.Tensor,
    T_top: tf.Tensor,
) -> None:
    bedrock = state.bedrock_temperature
    cfg_thermal = cfg.processes.bedrock_temperature.thermal
    T_pmp_ref = cfg.processes.enthalpy.thermal.T_pmp_ref

    theta_ref = T_top - T_pmp_ref

    # A tensor time step: a Python float would retrace the solve at each new value
    dtheta0, theta1, flux_ref, conductance = solve_column(
        bedrock.theta,
        state.geothermal_heat_flux,
        theta_ref,
        bedrock.dz,
        tf.convert_to_tensor(dt * SPY, tf.float32),
        cfg_thermal.k_bedrock,
        cfg_thermal.bedrock_density * cfg_thermal.c_bedrock,
    )
    bedrock.pending = dict(
        dtheta0=dtheta0,
        theta1=theta1,
        coupled=coupled,
        theta_ref=theta_ref,
        flux_ref=flux_ref,
        conductance=conductance,
    )

    # Until the step is completed: the bedrock temperature if the ice base stays as it is
    theta = compute_end_temperature(bedrock.theta, dtheta0, theta1, theta_ref)
    state.T_bedrock = theta + T_pmp_ref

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

    # Same step as the vertical update of the enthalpy, when it is due
    dt = vertical_update_dt(cfg, state)
    prepare = dt is not None and float(dt) > 0.0

    if bedrock.theta is None or bedrock.pending is not None or prepare:
        T_ice, coupled, T_top = compute_top(cfg, state)
        if bedrock.theta is None:
            _bootstrap(cfg, state, T_top)
        if bedrock.pending is not None:
            _complete(cfg, state, T_ice)
        if prepare:
            _prepare(cfg, state, dt, coupled, T_top)


def finalize(cfg: DictConfig, state: State) -> None:
    pass


def compute_diagnostics(
    cfg: DictConfig, state: State, requested: Optional[set] = None
) -> None:
    """Bedrock temperature (K) and heat flux at its top (W m^-2) at the end of the step."""
    bedrock = state.bedrock_temperature
    if bedrock.pending is not None:
        T_ice, _, _ = compute_top(cfg, state)
        theta, heat_flux_top = _evaluate(cfg, state, T_ice)
    else:
        theta, heat_flux_top = bedrock.theta, bedrock.heat_flux_top
    if theta is None:
        return

    computed = {
        "T_bedrock": theta + cfg.processes.enthalpy.thermal.T_pmp_ref,
        "bedrock_heat_flux": heat_flux_top,
    }
    for var in requested if requested is not None else computed:
        setattr(state, var, computed[var])


def compute_heat_content(cfg: DictConfig, state: State) -> tf.Tensor:
    """Heat content of the bedrock columns relative to T_pmp_ref (J m^-2)."""
    cfg_thermal = cfg.processes.bedrock_temperature.thermal
    bedrock = state.bedrock_temperature
    return heat_content(
        bedrock.theta, bedrock.dz, cfg_thermal.bedrock_density * cfg_thermal.c_bedrock
    )
