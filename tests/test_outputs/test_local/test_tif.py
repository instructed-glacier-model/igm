#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""GeoTIFF outputs: north-up rasters, in the projection of the input."""

import numpy as np
import rasterio

from .helpers import initialize_output, save


def test_tif_files_hold_the_fields_north_up(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg, state = initialize_output(
        tmp_path, file_format_list=["tif"], vars_to_save=["thk", "T"], write_ts=False
    )
    state.pyproj_srs = "EPSG:32632"
    thk = np.arange(6, dtype=np.float32).reshape(2, 3)  # row 0 is the south
    save(cfg, state, 10.0, thk=thk, last=True)

    with rasterio.open(tmp_path / "thk-0010.0.tif") as tif:
        np.testing.assert_array_equal(tif.read(1), np.flipud(thk))
        assert tif.crs.to_epsg() == 32632
        # outer corner of the north-west cell (x = 0, y = 100, 100 m cells)
        assert tif.transform == rasterio.Affine(100.0, 0.0, -50.0, 0.0, -100.0, 150.0)
        assert tif.xy(0, 0) == (0.0, 100.0)
    assert not list(tmp_path.glob("T-*.tif"))  # 3-D fields are not written to GeoTIFF
