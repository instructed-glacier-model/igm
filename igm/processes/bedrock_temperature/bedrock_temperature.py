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

from typing import Optional

from omegaconf import DictConfig

from igm.common import State
from igm.processes.enthalpy.enthalpy import vertical_update_dt

from .solver import complete_step, evaluate_step, prepare_step
from .top import compute_top
from .utils import checks, initialize_bedrock_fields, initialize_profile


def initialize(cfg: DictConfig, state: State) -> None:
    """Initialize bedrock_temperature module state variables."""

    # Do preliminary checks
    checks(cfg, state)

    # Initialize the bedrock grid, the geothermal flux and a restart temperature
    initialize_bedrock_fields(cfg, state)


def update(cfg: DictConfig, state: State) -> None:
    """Advance the bedrock temperature and update the basal heat flux of the ice."""
    if hasattr(state, "logger"):
        state.logger.info(f"Update BEDROCK_TEMPERATURE at time: {state.t.numpy()}")

    bedrock = state.bedrock_temperature

    # Same step as the vertical update of the enthalpy, when it is due
    dt = vertical_update_dt(cfg, state)
    prepare = dt is not None and float(dt) > 0.0

    if bedrock.theta is None or bedrock.pending is not None or prepare:
        # Temperatures at the base of the ice and the top of the bedrock
        T_ice, coupled, T_top = compute_top(cfg, state)

        # Steady profile at the first update, without restart
        if bedrock.theta is None:
            initialize_profile(cfg, state, T_top)

        # Previous step, from the ice base temperature at its end
        if bedrock.pending is not None:
            complete_step(cfg, state, T_ice)

        # New step, for any ice base temperature
        if prepare:
            prepare_step(cfg, state, dt, coupled, T_top)


def finalize(cfg: DictConfig, state: State) -> None:
    pass


def compute_diagnostics(
    cfg: DictConfig, state: State, requested: Optional[set] = None
) -> None:
    """Bedrock temperature (K) and top heat flux (W m^-2) at the end of the step."""
    bedrock = state.bedrock_temperature
    if bedrock.pending is not None:
        T_ice, _, _ = compute_top(cfg, state)
        theta, heat_flux_top = evaluate_step(cfg, state, T_ice)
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
