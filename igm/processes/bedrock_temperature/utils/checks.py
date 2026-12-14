#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

from omegaconf import DictConfig

from igm.common import State


def checks(cfg: DictConfig, state: State) -> None:
    """
    Validate configuration compatibility for the bedrock_temperature module.

    Requires the enthalpy module, listed after this one, a grid of at least
    three levels that is not finer at the bottom, and, for a restart from
    T_bedrock, the geothermal flux and the same number of levels.

    Raises:
        ValueError: If configuration requirements are not met.
    """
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
