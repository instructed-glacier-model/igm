#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Shared setup for the tests of the local input module."""

from pathlib import Path

import numpy as np
import xarray as xr
from omegaconf import OmegaConf

import igm
from igm.common import State
from igm.inputs import local

DEFAULTS = OmegaConf.load(Path(igm.__file__).parent / "conf" / "inputs" / "local.yaml")


def grid_dataset(x=(0.0, 100.0, 200.0), y=(0.0, 100.0), **fields):
    """A dataset of `fields`, each a constant or an array on the (y, x) grid."""

    shape = (len(y), len(x))
    data_vars = {
        name: (("y", "x"), np.broadcast_to(np.float32(value), shape).copy())
        for name, value in fields.items()
    }
    return xr.Dataset(data_vars, coords={"x": list(x), "y": list(y)})


def load(tmp_path, ds=None, start=None, **local_cfg):
    """Run inputs.local, on `ds` written to tmp_path/input.nc if given."""

    if ds is not None:
        ds.to_netcdf(tmp_path / "input.nc")

    processes = {}
    if start is not None:
        processes["time"] = {"start": start}

    cfg = OmegaConf.merge(
        {"core": {"folder_data": "."}, "inputs": DEFAULTS, "processes": processes},
        {"inputs": {"local": local_cfg}},
    )
    state = State()
    state.original_cwd = tmp_path
    local.run(cfg, state)
    return state
