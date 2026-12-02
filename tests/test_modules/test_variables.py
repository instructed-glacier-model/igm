#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""The registry of state variables, igm/common/variables/variables.yaml."""

import pytest

from igm.common import load_builtin_aliases
from igm.common.variables import VARIABLES, cf_units


def test_every_variable_has_the_conf_help_keys():
    for name, variable in VARIABLES.items():
        assert list(variable) == ["Module", "Shape", "Units", "Description"], name
        assert all(isinstance(value, str) and value for value in variable.values())


def test_every_unit_converts_to_cf_notation():
    for name, variable in VARIABLES.items():
        assert not set("^{}°") & set(cf_units(variable["Units"])), name


@pytest.mark.parametrize(
    "units, expected",
    [
        ("m yr^{-1}", "m yr-1"),
        ("kg m^{-2} yr^{-1}", "kg m-2 yr-1"),
        ("km^{3}", "km3"),
        ("°C", "degC"),
        ("dimless", "1"),
    ],
)
def test_cf_units(units, expected):
    assert cf_units(units) == expected


def test_variables_are_listed_by_canonical_name():
    aliases = load_builtin_aliases("descriptive", "pism")
    assert not [name for name in VARIABLES if aliases.get(name, name) != name]
