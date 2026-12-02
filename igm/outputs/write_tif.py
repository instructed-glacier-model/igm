#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Write fields to GeoTIFF files at each save, one per field: <name>-<year>.tif."""

import numpy as np
import rasterio
from omegaconf import DictConfig

from igm.common.core import State
from igm.outputs.local import write_geotiff


def initialize(cfg: DictConfig, state: State) -> None:
    pass


def run(cfg: DictConfig, state: State) -> None:
    if not state.saveresult:
        return

    year = str(int(state.t)).zfill(6)
    for name in cfg.outputs.write_tif.vars_to_save:
        if not hasattr(state, name) or len(getattr(state, name).shape) != 2:
            continue
        path = f"{name}-{year}.tif"
        field = getattr(state, name).numpy()
        # Inputs from load_tif: same raster profile (crs, transform, dtype, nodata)
        if hasattr(state, "profile_tif_file"):
            with rasterio.open(path, "w", **state.profile_tif_file) as tif:
                tif.write(np.flipud(field), 1)
        else:
            write_geotiff(path, field, state)
