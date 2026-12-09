#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

import math

from omegaconf import DictConfig

from igm.common import State


def checks(cfg: DictConfig, state: State) -> None:
    """
    Validate configuration compatibility for the enthalpy module.

    Requires iceflow with a supported sliding law. The thickness process is
    optional; when enabled, it must initialize before enthalpy. Fixed geometry
    uses the thickness field supplied by the inputs.

    Raises:
        ValueError: If configuration requirements are not met.
    """
    if "iceflow" not in cfg.processes:
        raise ValueError("The 'iceflow' module is required for the 'enthalpy' module.")

    if "thk" in cfg.processes and not hasattr(state, "thk_components"):
        raise ValueError(
            "When thickness evolution is enabled, initialize 'thk' before 'enthalpy'. "
            "Place 'thk' before 'enthalpy' in the process list."
        )

    vertical_update_freq = float(cfg.processes.enthalpy.solver.vertical_update_freq)
    if not math.isfinite(vertical_update_freq):
        raise ValueError("enthalpy.solver.vertical_update_freq must be finite.")

    law = cfg.processes.iceflow.physics.sliding.law
    if law not in ("weertman", "mohr_coulomb"):
        raise ValueError(
            f"The enthalpy module currently supports sliding laws "
            f"'weertman' and 'mohr_coulomb' (got '{law}')."
        )
