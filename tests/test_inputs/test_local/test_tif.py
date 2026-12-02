#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Loading a folder of GeoTIFF files."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from .helpers import load


def write_tif(path, field, transform, crs="EPSG:32632"):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=field.shape[0],
        width=field.shape[1],
        count=1,
        dtype=field.dtype,
        crs=crs,
        transform=transform,
    ) as tif:
        tif.write(field, 1)


def test_each_file_becomes_a_field(tmp_path):
    transform = from_origin(-50.0, 150.0, 100.0, 100.0)  # north-up, 100 m cells
    topg = np.arange(6, dtype=np.float32).reshape(2, 3)  # row 0 is the north
    write_tif(tmp_path / "topg.tif", topg, transform)
    write_tif(tmp_path / "smb.tiff", np.ones((2, 3), np.float32), transform)

    state = load(tmp_path, type="tif")

    np.testing.assert_array_equal(state.x, [0.0, 100.0, 200.0])
    np.testing.assert_array_equal(state.y, [0.0, 100.0])
    np.testing.assert_array_equal(state.topg, np.flipud(topg))
    np.testing.assert_array_equal(state.smb, np.ones((2, 3)))
    assert state.pyproj_srs == "EPSG:32632"


def test_files_on_different_grids_are_an_error(tmp_path):
    field = np.zeros((2, 3), np.float32)
    write_tif(tmp_path / "topg.tif", field, from_origin(-50.0, 150.0, 100.0, 100.0))
    write_tif(tmp_path / "thk.tif", field, from_origin(0.0, 150.0, 100.0, 100.0))

    with pytest.raises(ValueError, match="not on the grid"):
        load(tmp_path, type="tif")
