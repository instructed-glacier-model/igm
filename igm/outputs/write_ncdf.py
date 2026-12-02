#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Write fields to a NetCDF file with netCDF4, appending one time step per save."""

import numpy as np
from netCDF4 import Dataset, Variable
from omegaconf import DictConfig

from igm.common.core import State
from igm.common.variables import netcdf_attributes
from igm.outputs.local import compute_speeds, current_time
from igm.utils.ncdf_dims import vertical_dim_name, vertical_size_reference


def initialize(cfg: DictConfig, state: State) -> None:
    state._write_ncdf_created = False
    state._write_ncdf_handle = None


def run(cfg: DictConfig, state: State) -> None:
    ncdf_cfg = cfg.outputs.write_ncdf

    if state.saveresult:
        if hasattr(state, "logger"):
            state.logger.info(f"write_ncdf: save at t = {current_time(state)}")

        compute_speeds(state, ncdf_cfg.vars_to_save)

        nc = state._write_ncdf_handle
        if not state._write_ncdf_created:
            nc = create_file(cfg, state)
            state._write_ncdf_created = True
        elif nc is None:
            nc = Dataset(ncdf_cfg.output_file, "a")

        append(nc, state)
        state._write_ncdf_handle = nc

    # With keep_open, the file stays open between saves, until the end of the run
    keep_open = ncdf_cfg.get("keep_open", False)
    if not (keep_open and getattr(state, "continue_run", False)):
        close_file(state)


def close_file(state: State) -> None:
    if state._write_ncdf_handle is not None:
        state._write_ncdf_handle.close()
        state._write_ncdf_handle = None


def create_file(cfg: DictConfig, state: State) -> Dataset:
    """Create the file: coordinates, and one variable per 2-D or 3-D saved field."""

    ncdf_cfg = cfg.outputs.write_ncdf
    nz_ref = vertical_size_reference(cfg)

    nc = Dataset(ncdf_cfg.output_file, "w", format="NETCDF4")
    if hasattr(state, "pyproj_srs"):
        nc.pyproj_srs = state.pyproj_srs

    nc.createDimension("time", None)
    nc.createDimension("y", state.y.shape[0])
    nc.createDimension("x", state.x.shape[0])
    create_axis(nc, "time", "T", netcdf_attributes("t"))
    create_axis(nc, "y", "Y", netcdf_attributes("y"))[:] = state.y.numpy()
    create_axis(nc, "x", "X", netcdf_attributes("x"))[:] = state.x.numpy()

    compression = {}
    if ncdf_cfg.complevel > 0:
        compression = dict(zlib=True, complevel=ncdf_cfg.complevel, shuffle=True)

    for name in ncdf_cfg.vars_to_save:
        if not hasattr(state, name):
            continue
        shape = tuple(getattr(state, name).shape)
        if len(shape) == 2:
            dims = ("time", "y", "x")
        elif len(shape) == 3:
            zdim = vertical_dim_name(shape[0], nz_ref)
            if zdim not in nc.dimensions:
                nc.createDimension(zdim, shape[0])
                create_axis(nc, zdim, "Z", {"long_name": zdim})[:] = np.arange(shape[0])
            dims = ("time", zdim, "y", "x")
        else:
            continue
        # One chunk per save, so that each append compresses only its slice
        var = nc.createVariable(
            name, "f4", dims, chunksizes=(1,) + shape, **compression
        )
        var.setncatts(netcdf_attributes(name))

    return nc


def create_axis(nc: Dataset, name: str, axis: str, attributes: dict) -> Variable:
    var = nc.createVariable(name, "f4", (name,))
    var.setncatts({**attributes, "axis": axis})
    return var


def append(nc: Dataset, state: State) -> None:
    """Write the time and the fields (the variables of rank > 1) at the next index."""

    d = nc.dimensions["time"].size
    nc["time"][d] = current_time(state)
    for name, var in nc.variables.items():
        if var.ndim > 1 and hasattr(state, name):
            var[d] = getattr(state, name).numpy()
