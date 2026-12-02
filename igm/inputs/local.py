#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Load the input fields from a NetCDF file or from a folder of GeoTIFF files."""

from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
import tensorflow as tf
import xarray as xr
from omegaconf import DictConfig, OmegaConf

from igm.common.core import State

from .complete_data import complete_data
from .include_icemask import include_icemask

# Larger values are fill values that the input does not declare
FILL_VALUE = 1.0e35


def run(cfg: DictConfig, state: State) -> None:

    local_cfg = cfg.inputs.local
    folder = state.original_cwd.joinpath(cfg.core.folder_data)

    if local_cfg.type == "netcdf":
        ds = open_netcdf(folder / local_cfg.filename, input_time(cfg))
    elif local_cfg.type in ["tif", "tiff"]:
        ds = open_geotiffs(folder)
    else:
        raise ValueError(
            f"inputs.local.type: unknown type '{local_cfg.type}', "
            "use 'netcdf' or 'tif'."
        )

    pyproj_srs = ds.attrs.get("pyproj_srs")

    ds = regular_grid(ds)
    ds = mask_fill_values(ds)
    ds = crop(ds, local_cfg.crop)
    ds = coarsen(ds, local_cfg.coarsening)

    # Tensors, not variables: processes rebind input fields, they never assign them
    for name, field in ds.data_vars.items():
        if field.ndim > 0 and is_numeric(field):
            setattr(state, name, tf.constant(field.values.astype("float32")))
    state.x = tf.constant(ds.x.values.astype("float32"))
    state.y = tf.constant(ds.y.values.astype("float32"))

    if pyproj_srs is not None:
        state.pyproj_srs = str(pyproj_srs)

    if hasattr(state, "logger"):
        state.logger.info(f"inputs.local: {ds.sizes['y']} x {ds.sizes['x']} grid")

    complete_data(state, water_level=local_cfg.water_level)

    if local_cfg.icemask.include:
        include_icemask(
            state,
            mask_shapefile=folder / local_cfg.icemask.shapefile,
            mask_invert=local_cfg.icemask.invert,
        )


def input_time(cfg: DictConfig) -> Optional[float]:
    """Time to load: inputs.local.time, else processes.time.start, else None."""

    time = OmegaConf.select(cfg, "inputs.local.time")
    if time is None:
        time = OmegaConf.select(cfg, "processes.time.start")

    return time


def open_netcdf(path: Path, time: Optional[float]) -> xr.Dataset:
    """The NetCDF file `path`, reading only `time` (None: the first) if it has times."""

    with xr.open_dataset(path, decode_times=False) as nc:
        ds = nc
        if "time" in nc.dims:
            ds = nc.isel(time=time_index(nc.time.values, time, path))
        return ds.load()


def time_index(times: np.ndarray, time: Optional[float], path: Path) -> int:
    """Index of `time` in `times`, up to single-precision rounding; 0 if None."""

    if time is None:
        return 0

    index = int(np.argmin(np.abs(times - time)))
    if not np.isclose(times[index], time, rtol=1.0e-6, atol=1.0e-6):
        raise ValueError(
            f"inputs.local: time {time} is not in {path}, whose times are "
            f"{times.tolist()}."
        )

    return index


def open_geotiffs(folder: Path) -> xr.Dataset:
    """The GeoTIFF files of `folder`, each a field named after its file."""

    paths = sorted(folder.glob("*.tif")) + sorted(folder.glob("*.tiff"))
    if not paths:
        raise FileNotFoundError(f"inputs.local: no GeoTIFF file in {folder}.")

    with rasterio.open(paths[0]) as tif:
        transform, shape, crs = tif.transform, tif.shape, tif.crs

    fields = {}
    for path in paths:
        with rasterio.open(path) as tif:
            same_cells = np.allclose(
                tif.transform[:6], transform[:6], rtol=0.0, atol=1e-3 * abs(transform.a)
            )
            if not same_cells or tif.shape != shape or tif.crs != crs:
                raise ValueError(
                    f"inputs.local: {path.name} is not on the grid of "
                    f"{paths[0].name}."
                )
            fields[path.stem] = (("y", "x"), tif.read(1))

    # Cell centres
    x = transform.c + (np.arange(shape[1]) + 0.5) * transform.a
    y = transform.f + (np.arange(shape[0]) + 0.5) * transform.e

    attrs = {}
    if crs is not None:
        attrs["pyproj_srs"] = crs.to_string()

    return xr.Dataset(fields, coords={"x": x, "y": y}, attrs=attrs)


def regular_grid(ds: xr.Dataset) -> xr.Dataset:
    """Drop length-1 dimensions other than x and y (e.g. band), and sort x and y."""

    extra = [
        dim for dim, size in ds.sizes.items() if size == 1 and dim not in ("x", "y")
    ]

    return ds.squeeze(extra, drop=True).sortby(["x", "y"])


def is_numeric(field: xr.DataArray) -> bool:
    """Whether `field` holds numbers, unlike a CF grid-mapping variable (|S1)."""

    return field.dtype.kind in "biuf"


def mask_fill_values(ds: xr.Dataset) -> xr.Dataset:
    """Turn undeclared fill values (> FILL_VALUE) of numeric fields into NaN."""

    for name, field in list(ds.data_vars.items()):
        if is_numeric(field):
            ds[name] = field.where(field <= FILL_VALUE)

    return ds


def crop(ds: xr.Dataset, bounds: DictConfig) -> xr.Dataset:
    """Keep the grid within `bounds`; a null bound leaves its side open."""

    return ds.sel(x=slice(bounds.xmin, bounds.xmax), y=slice(bounds.ymin, bounds.ymax))


def coarsen(ds: xr.Dataset, coarsening: DictConfig) -> xr.Dataset:
    """Average the fields over blocks of `ratio` x `ratio` cells."""

    ratio = coarsening.ratio
    if ratio <= 1:
        return ds
    if ratio != int(ratio):
        raise ValueError(f"inputs.local.coarsening.ratio: {ratio} is not an integer.")

    return ds.coarsen(x=int(ratio), y=int(ratio), boundary=coarsening.boundary).mean()
