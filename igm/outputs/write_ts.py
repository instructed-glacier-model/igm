#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Write the ice volume and the glaciated area to a NetCDF time series at each save."""

from netCDF4 import Dataset
from omegaconf import DictConfig

from igm.common.core import State
from igm.common.variables import netcdf_attributes
from igm.outputs.local import ice_volume_and_area


def initialize(cfg: DictConfig, state: State) -> None:
    with Dataset(cfg.outputs.write_ts.output_file, "w", format="NETCDF4") as nc:
        nc.createDimension("time", None)
        nc.createVariable("time", "f4", ("time",)).setncatts(
            {**netcdf_attributes("t"), "axis": "T"}
        )
        for name in ("vol", "area"):
            nc.createVariable(name, "f4", ("time",)).setncatts(netcdf_attributes(name))


def run(cfg: DictConfig, state: State) -> None:
    if not state.saveresult:
        return

    if hasattr(state, "logger"):
        state.logger.info(f"write_ts: save at t = {state.t.numpy()}")

    vol, area = ice_volume_and_area(state)

    with Dataset(cfg.outputs.write_ts.output_file, "a") as nc:
        d = nc.dimensions["time"].size
        nc["time"][d] = state.t.numpy()
        nc["vol"][d] = vol
        nc["area"][d] = area
