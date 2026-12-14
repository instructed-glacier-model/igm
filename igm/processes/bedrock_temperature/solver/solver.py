#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

from typing import Tuple

import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State

from .utils import compute_end_temperature, solve_column


def prepare_step(
    cfg: DictConfig,
    state: State,
    dt: tf.Tensor,
    coupled: tf.Tensor,
    T_top: tf.Tensor,
) -> None:
    """
    Solve a step of the bedrock for any top temperature, before the enthalpy.

    Gives the enthalpy module the heat flux at the top of the bedrock as a
    linear function of the temperature at the ice base, which it applies as a
    Robin condition; the step is completed at the next update, from the new
    ice base temperature.

    Args:
        dt: Time covered by the vertical update of the enthalpy (yr).
        coupled: Columns under grounded ice, whose top is the ice base.
        T_top: Current temperature at the top of the bedrock (K).

    Updates state.basal_heat_flux (W m^-2), state.basal_heat_flux_conductance
    (W m^-2 K^-1), state.basal_heat_flux_T_ref (K) and, until the step is
    completed, state.T_bedrock (K) for an ice base that stays as it is.
    """
    cfg_thermal = cfg.processes.bedrock_temperature.thermal

    k_bedrock = cfg_thermal.k_bedrock
    rho_c = cfg_thermal.bedrock_density * cfg_thermal.c_bedrock
    T_pmp_ref = cfg.processes.enthalpy.thermal.T_pmp_ref

    bedrock = state.bedrock_temperature
    theta_ref = T_top - T_pmp_ref

    # A tensor time step: a Python float would retrace the solve at each new value
    spy = 31556926.0
    dtheta0, theta1, flux_ref, conductance = solve_column(
        bedrock.theta,
        state.geothermal_heat_flux,
        theta_ref,
        bedrock.dz,
        tf.convert_to_tensor(dt * spy, tf.float32),
        k_bedrock,
        rho_c,
    )
    bedrock.pending = dict(
        dtheta0=dtheta0,
        theta1=theta1,
        coupled=coupled,
        theta_ref=theta_ref,
        flux_ref=flux_ref,
        conductance=conductance,
    )

    # Until the step is completed: the temperature for an ice base that stays as it is
    theta = compute_end_temperature(bedrock.theta, dtheta0, theta1, theta_ref)
    state.T_bedrock = theta + T_pmp_ref

    state.basal_heat_flux = flux_ref
    state.basal_heat_flux_conductance = tf.where(coupled, conductance, 0.0)
    state.basal_heat_flux_T_ref = T_top


def evaluate_step(
    cfg: DictConfig, state: State, T_ice: tf.Tensor
) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Evaluate the pending step from the temperature at the ice base.

    Args:
        T_ice: Temperature at the base of the ice (K).

    Returns:
        Tuple of the bedrock temperature minus T_pmp_ref (K) and the heat flux
        leaving its top (W m^-2) at the end of the step.
    """
    T_pmp_ref = cfg.processes.enthalpy.thermal.T_pmp_ref

    bedrock = state.bedrock_temperature
    pending = bedrock.pending

    theta_ice = T_ice - T_pmp_ref
    theta_top = tf.where(pending["coupled"], theta_ice, pending["theta_ref"])

    theta = compute_end_temperature(
        bedrock.theta, pending["dtheta0"], pending["theta1"], theta_top
    )
    heat_flux_top = pending["flux_ref"] - pending["conductance"] * (
        theta_top - pending["theta_ref"]
    )
    return theta, heat_flux_top


def complete_step(cfg: DictConfig, state: State, T_ice: tf.Tensor) -> None:
    """
    Complete the pending step, now that the enthalpy module has solved the ice.

    Args:
        T_ice: Temperature at the base of the ice at the end of the step (K).
    """
    bedrock = state.bedrock_temperature
    bedrock.theta, bedrock.heat_flux_top = evaluate_step(cfg, state, T_ice)
    bedrock.pending = None
