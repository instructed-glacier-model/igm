#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Description and units of the IGM state variables.

They live in ``variables.yaml``, keyed by canonical name, in the conf_help format
(Module, Shape, Units, Description). The output modules write them as NetCDF
attributes; the documentation renders them as the table of IGM variables.
"""

import re
from pathlib import Path

import yaml

from igm.common.core import State

with open(Path(__file__).parent / "variables.yaml", encoding="utf-8") as f:
    VARIABLES = yaml.safe_load(f)


def cf_units(units: str) -> str:
    """Units in CF (UDUNITS) notation: m yr^{-1} -> m yr-1; arrhenius keeps n."""

    if units == "dimless":
        return "1"

    return re.sub(r"\^\{([^}]*)\}", r"\1", units.replace("°C", "degC"))


def netcdf_attributes(name: str) -> dict[str, str]:
    """NetCDF attributes of the variable `name` (or of its alias); {} if unlisted."""

    variable = VARIABLES.get(State.canonical_name(name))
    if variable is None:
        return {}

    return {
        "long_name": variable["Description"],
        "units": cf_units(variable["Units"]),
    }
