#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Save the state to NetCDF (appended in place), and optionally to Zarr and GeoTIFF."""

import importlib.util
import logging
import os
import shutil
from typing import Iterable

import numpy as np
import rasterio
import xarray as xr
from netCDF4 import Dataset
from numpy.typing import ArrayLike
from omegaconf import DictConfig
from rasterio.transform import from_origin
from xarray.conventions import encode_cf_variable

from igm.common.core import State
from igm.common.variables import netcdf_attributes
from igm.utils.math.getmag import getmag
from igm.utils.ncdf_dims import (
    vertical_dim_name,
    vertical_dims_in_use,
    vertical_size_reference,
)

# The igm logger, as state.logger
LOGGER = logging.getLogger("igm")

# zlib is built into netCDF-C; zstd and bzip2 need its HDF5 filter plugins
NETCDF_CODECS = ("zlib", "zstd", "bzip2")

# Speeds computed at save time from their two horizontal components
SPEEDS = {
    "velbar_mag": ("ubar", "vbar"),
    "velsurf_mag": ("uvelsurf", "vvelsurf"),
    "velbase_mag": ("uvelbase", "vvelbase"),
    "velsurfobs_mag": ("uvelsurfobs", "vvelsurfobs"),
}

# Coordinates: the state variable that describes each one, and its CF axis
COORDINATES = {"x": ("x", "X"), "y": ("y", "Y"), "time": ("t", "T")}


def initialize(cfg: DictConfig, state: State) -> None:
    local_cfg = cfg.outputs.local
    formats = local_cfg.file_format_list

    check_compression(local_cfg)

    state.local_files = {}
    if "netcdf" in formats:
        state.local_files["netcdf"] = NetCDFFile(local_cfg.output_file, local_cfg)
    if "zarr" in formats:
        state.local_files["zarr"] = ZarrStore(zarr_path(local_cfg.output_file))
    if local_cfg.write_ts:
        state.local_files["ts"] = NetCDFFile(local_cfg.output_ts_file, local_cfg)


def run(cfg: DictConfig, state: State) -> None:
    if state.saveresult:
        save(cfg, state)

    if not getattr(state, "continue_run", False):
        close_files(state)


def save(cfg: DictConfig, state: State) -> None:
    local_cfg = cfg.outputs.local
    files = state.local_files

    if hasattr(state, "logger"):
        state.logger.info(f"outputs.local: save at t = {current_time(state)}")

    compute_speeds(state, local_cfg.vars_to_save)

    if "netcdf" in files or "zarr" in files:
        ds = fields_dataset(cfg, state)
        if "netcdf" in files:
            files["netcdf"].write(ds)
        if "zarr" in files:
            files["zarr"].write(ds)

    if "tif" in local_cfg.file_format_list:
        write_tif(state, local_cfg.vars_to_save)

    if "ts" in files:
        files["ts"].write(time_series_dataset(state))


def close_files(state: State) -> None:
    for file in state.local_files.values():
        file.close()


def compute_speeds(state: State, names: Iterable[str]) -> None:
    """Compute the speeds of SPEEDS among `names`, if their components exist."""

    for name in names:
        name = State.canonical_name(name)
        if name in SPEEDS:
            u, v = SPEEDS[name]
            if hasattr(state, u) and hasattr(state, v):
                setattr(state, name, getmag(getattr(state, u), getattr(state, v)))


def ice_volume_and_area(state: State) -> tuple[np.float32, np.float32]:
    """Ice volume (km3, Href included) and glaciated area (km2, thk > 1 m)."""

    cell_area = state.dx**2
    vol = np.sum(state.thk + getattr(state, "Href", 0.0)) * cell_area / 10**9
    area = np.sum(state.thk > 1) * cell_area / 10**6

    return np.float32(vol), np.float32(area)


def current_time(state: State) -> np.floating:
    """Time of the save: state.t, or 0 when no module evolves the time."""

    if hasattr(state, "t"):
        return state.t.numpy()

    return np.float32(0.0)


def coordinate(name: str, values: ArrayLike) -> tuple[str, ArrayLike, dict]:
    """The coordinate `name`, described as its state variable, with its CF axis."""

    variable, axis = COORDINATES[name]
    return (name, values, {**netcdf_attributes(variable), "axis": axis})


def fields_dataset(cfg: DictConfig, state: State) -> xr.Dataset:
    """The fields of `vars_to_save` at the current time, as a one-step xr.Dataset."""

    nz_ref = vertical_size_reference(cfg)

    data_vars = {}
    for name in cfg.outputs.local.vars_to_save:
        if not hasattr(state, name):
            continue
        field = getattr(state, name).numpy()
        if field.ndim == 2:
            dims = ("y", "x")
        elif field.ndim == 3:
            dims = (vertical_dim_name(field.shape[0], nz_ref), "y", "x")
        else:
            raise ValueError(
                f"outputs.local: cannot save '{name}', of shape {field.shape}: only "
                "2-D (y, x) and 3-D (z, y, x) fields can be saved."
            )
        # xr.Variable, not DataArray: the same dataset, built 2-3x faster
        data_vars[name] = xr.Variable(
            ("time",) + dims, field[np.newaxis], netcdf_attributes(name)
        )

    coords = {
        "x": coordinate("x", state.x.numpy()),
        "y": coordinate("y", state.y.numpy()),
        "time": coordinate("time", [current_time(state)]),
    }

    if nz_ref is not None:
        coords["z"] = ("z", np.arange(nz_ref))

    # Iceflow and enthalpy have independent vertical grids, each its own dimension
    for dim, size in vertical_dims_in_use(data_vars).items():
        coords[dim] = (dim, np.arange(size))

    return xr.Dataset(
        data_vars, coords, attrs={"pyproj_srs": getattr(state, "pyproj_srs", "")}
    )


def time_series_dataset(state: State) -> xr.Dataset:
    """Ice volume and glaciated area at the current time, as a one-step xr.Dataset."""

    vol, area = ice_volume_and_area(state)

    return xr.Dataset(
        {
            "vol": ("time", [vol], netcdf_attributes("vol")),
            "area": ("time", [area], netcdf_attributes("area")),
        },
        coords={"time": coordinate("time", [current_time(state)])},
    )


class NetCDFFile:
    """A NetCDF file that xarray creates and netCDF4 appends to, one save at a time.

    xarray cannot append along a dimension, so later saves are CF-encoded by xarray
    and written by netCDF4 at the next time index, without reading the file back.
    """

    def __init__(self, path: str, local_cfg: DictConfig) -> None:
        self.path = path
        self.local_cfg = local_cfg
        self.created = False
        self.encoding = None
        self.handle = None

    def write(self, ds: xr.Dataset) -> None:
        if self.created:
            self.append(ds)
        else:
            self.create(ds)

    def create(self, ds: xr.Dataset) -> None:
        self.encoding = netcdf_encoding(self.local_cfg, ds)
        ds.to_netcdf(
            self.path, mode="w", unlimited_dims=["time"], encoding=self.encoding
        )
        self.created = True

        # Held from the start, so that no reader can open it first and block appends
        if self.local_cfg.keep_open:
            try:
                self.handle = open_for_append(self.path)
            except OSError:
                pass

    def append(self, ds: xr.Dataset) -> None:
        nc = self.handle
        if nc is None:
            try:
                nc = open_for_append(self.path)
            except OSError:
                # HDF5 refuses to write to a file that another program reads
                self.append_to_copy(ds)
                return

        append_slice(nc, ds, self.encoding, self.path)

        if self.local_cfg.keep_open:
            nc.sync()
            self.handle = nc
        else:
            nc.close()

    def append_to_copy(self, ds: xr.Dataset) -> None:
        """Append `ds` to a copy of the file, put in place of the one held open."""

        LOGGER.warning(
            f"outputs.local: {self.path} is open in another program, so this save "
            "is appended to a copy that replaces it."
        )

        tmp_path = f"{self.path}.tmp"
        shutil.copyfile(self.path, tmp_path)
        nc = open_for_append(tmp_path)
        append_slice(nc, ds, self.encoding, self.path)
        nc.close()
        os.replace(tmp_path, self.path)

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None


def netcdf_encoding(local_cfg: DictConfig, ds: xr.Dataset) -> dict[str, dict]:
    """One chunk per save, so that each append writes and compresses only its slice."""

    compression = {}
    if local_cfg.complevel > 0:
        compression = dict(
            compression=local_cfg.compression,
            complevel=local_cfg.complevel,
            shuffle=True,
        )

    encoding = {}
    for name, var in ds.data_vars.items():
        if "time" not in var.dims or var.ndim < 2:
            continue
        encoding[name] = {"chunksizes": (1,) + var.shape[1:], **compression}
        if local_cfg.significant_digits is not None and var.dtype.kind == "f":
            encoding[name]["significant_digits"] = local_cfg.significant_digits

    return encoding


def check_compression(local_cfg: DictConfig) -> None:
    """Fail at startup, not at the first save, if netCDF-C lacks the chosen codec."""

    if local_cfg.complevel <= 0 or local_cfg.compression == "zlib":
        return

    codec = local_cfg.compression
    if codec not in NETCDF_CODECS:
        raise ValueError(
            f"outputs.local.compression: '{codec}' is not one of "
            f"{', '.join(NETCDF_CODECS)}."
        )

    with Dataset("check_compression.nc", "w", diskless=True) as nc:
        available = getattr(nc, f"has_{codec}_filter")()
    if not available:
        raise ValueError(
            f"outputs.local.compression: this netCDF-C build has no '{codec}' filter; "
            "use 'zlib', or point HDF5_PLUGIN_PATH to the HDF5 filter plugins."
        )


def open_for_append(file_path: str) -> Dataset:
    nc = Dataset(file_path, "a")

    # Values arrive CF-encoded by xarray
    nc.set_auto_maskandscale(False)

    # Each chunk is written once: caching it would only cost memory
    for var in nc.variables.values():
        if "time" in var.dimensions and var.ndim > 1:
            var.set_var_chunk_cache(size=0)

    return nc


def append_slice(
    nc: Dataset, ds: xr.Dataset, encoding: dict[str, dict], file_path: str
) -> None:
    """Write the time-dependent variables of `ds` at the next time index of `nc`."""

    d = nc.dimensions["time"].size
    for name, var in ds.variables.items():
        if "time" not in var.dims:
            continue
        if name not in nc.variables:
            LOGGER.warning(
                f"outputs.local: '{name}' did not exist at the first save to "
                f"{file_path}, so it is not saved."
            )
            continue
        var = var.copy(deep=False)
        var.encoding = encoding.get(name, {})
        nc.variables[name][d, ...] = encode_cf_variable(var, name=name).values[0]


def zarr_path(output_file: str) -> str:
    """The Zarr store next to the NetCDF file: output.nc -> output.zarr."""

    return os.path.splitext(output_file)[0] + ".zarr"


class ZarrStore:
    """A Zarr store appended to at each save, its metadata consolidated at the end."""

    def __init__(self, path: str) -> None:
        if importlib.util.find_spec("zarr") is None:
            raise ImportError(
                "outputs.local: the 'zarr' format needs the optional `zarr` package "
                "(pip install zarr)."
            )

        self.path = path
        self.created = False

    def write(self, ds: xr.Dataset) -> None:
        if self.created:
            static = [
                name for name, var in ds.variables.items() if "time" not in var.dims
            ]
            ds.drop_vars(static).to_zarr(
                self.path, mode="a", append_dim="time", consolidated=False
            )
        else:
            encoding = {
                name: {"chunks": (1,) + var.shape[1:]}
                for name, var in ds.data_vars.items()
                if "time" in var.dims
            }
            ds.to_zarr(self.path, mode="w", encoding=encoding, consolidated=False)
            self.created = True

    def close(self) -> None:
        if self.created:
            import zarr

            zarr.consolidate_metadata(self.path)


def write_tif(state: State, names: Iterable[str]) -> None:
    """Write each 2-D field of `names` to its own GeoTIFF file, <name>-<time>.tif."""

    time = str(current_time(state)).zfill(6)
    for name in names:
        if hasattr(state, name) and len(getattr(state, name).shape) == 2:
            write_geotiff(f"{name}-{time}.tif", getattr(state, name).numpy(), state)


def write_geotiff(path: str, field: np.ndarray, state: State) -> None:
    """Write the 2-D `field` on the state grid as a north-up GeoTIFF file."""

    if field.ndim != 2:
        raise ValueError(
            f"cannot write a field of shape {field.shape} to {path}: GeoTIFF files "
            "hold 2-D (y, x) fields only."
        )

    x = state.x.numpy()
    y = state.y.numpy()
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=field.shape[0],
        width=field.shape[1],
        count=1,
        dtype=field.dtype,
        crs=getattr(state, "pyproj_srs", "") or None,
        transform=from_origin(x[0] - dx / 2, y[-1] + dy / 2, dx, dy),
    ) as tif:
        tif.write(np.flipud(field), 1)
