#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Loading a NetCDF file: grid, preprocessing, restart time and completed fields."""

import numpy as np
import pytest
import tensorflow as tf
from omegaconf import OmegaConf

from igm.common import State
from igm.inputs import local
from igm.processes.thk.masks import WATER_LEVEL_NO_OCEAN

from ...test_outputs.test_local.helpers import initialize_output, save
from .helpers import DEFAULTS, grid_dataset, load


def test_fields_become_tensors_of_the_state(tmp_path):
    state = load(tmp_path, grid_dataset(topg=10.0, smb=-1.0))

    for name in ["x", "topg", "smb", "thk", "usurf", "water_level", "X", "dX", "dx"]:
        field = getattr(state, name)
        assert tf.is_tensor(field) and not isinstance(field, tf.Variable), name
        assert field.dtype == tf.float32, name
    np.testing.assert_array_equal(state.x, [0.0, 100.0, 200.0])
    np.testing.assert_array_equal(state.smb, np.full((2, 3), -1.0))
    np.testing.assert_array_equal(state.thk, np.zeros((2, 3)))
    np.testing.assert_array_equal(state.usurf, state.topg)
    assert float(state.dx) == 100.0


def test_the_grid_is_sorted_by_increasing_y(tmp_path):
    topg = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    state = load(tmp_path, grid_dataset(y=(100.0, 0.0), topg=topg))

    np.testing.assert_array_equal(state.y, [0.0, 100.0])
    np.testing.assert_array_equal(state.topg, np.flipud(topg))


def test_a_crop_bound_at_zero_crops(tmp_path):
    ds = grid_dataset(x=(-100.0, 0.0, 100.0, 200.0), topg=1.0)
    state = load(tmp_path, ds, crop={"xmin": 0.0})

    np.testing.assert_array_equal(state.x, [0.0, 100.0, 200.0])


def test_a_float_coarsening_ratio_coarsens(tmp_path):
    x = (0.0, 100.0, 200.0, 300.0)
    topg = np.arange(8.0).reshape(2, 4)
    state = load(tmp_path, grid_dataset(x=x, topg=topg), coarsening={"ratio": 2.0})

    np.testing.assert_array_equal(state.x, [50.0, 250.0])
    np.testing.assert_array_equal(state.topg, [[2.5, 4.5]])


def test_length_one_dimensions_are_dropped(tmp_path):
    topg = np.arange(6.0).reshape(2, 3)
    ds = grid_dataset(topg=topg)
    ds["topg"] = ds.topg.expand_dims(band=[1])
    ds["air_temp"] = ds.topg.expand_dims(month=np.arange(12), axis=-1)
    state = load(tmp_path, ds)

    np.testing.assert_array_equal(state.topg, topg)
    assert state.air_temp.shape == (2, 3, 12)  # other dimensions are kept as they are


def test_a_fractional_coarsening_ratio_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="not an integer"):
        load(tmp_path, grid_dataset(topg=0.0), coarsening={"ratio": 1.5})


@pytest.mark.parametrize(
    "time, start, thk", [(10.0, 20.0, 11.0), (None, 20.0, 21.0), (None, None, 1.0)]
)
def test_a_restart_reads_one_time(tmp_path, time, start, thk):
    ds = grid_dataset(topg=0.0, thk=1.0).expand_dims(time=[0.0, 10.0, 20.0]).copy()
    ds["thk"] = ds.thk + ds.time
    state = load(tmp_path, ds, start=start, time=time)

    np.testing.assert_array_equal(state.thk, np.full((2, 3), thk))


def test_a_missing_restart_time_is_an_error(tmp_path):
    ds = grid_dataset(topg=0.0).expand_dims(time=[0.0, 10.0])
    with pytest.raises(ValueError, match=r"time 5\.0 is not in"):
        load(tmp_path, ds, time=5.0)


def test_restart_from_a_saved_output(tmp_path):
    cfg, out = initialize_output(tmp_path, vars_to_save=["thk", "T", "topg"])
    out.topg = tf.Variable(tf.fill((2, 3), 50.0))
    for t in (0.0, 1.0, 2.0):
        save(cfg, out, t, last=t == 2.0)

    state = load(tmp_path, filename="output.nc", time=1.0)

    np.testing.assert_array_equal(state.thk, np.full((2, 3), 2.0))
    np.testing.assert_array_equal(state.T, out.T)
    assert not hasattr(state, "time") and not hasattr(state, "z5")
    state.T -= 1.0  # as enthalpy updates E, which fails on a tf.Variable


def test_negative_thickness_is_clamped(tmp_path):
    state = load(tmp_path, grid_dataset(topg=0.0, thk=-0.5))

    np.testing.assert_array_equal(state.thk, np.zeros((2, 3)))


def test_the_projection_is_kept(tmp_path):
    ds = grid_dataset(topg=0.0)
    ds.attrs["pyproj_srs"] = "EPSG:32632"
    state = load(tmp_path, ds)

    assert state.pyproj_srs == "EPSG:32632"


def test_fill_values_and_grid_mapping(tmp_path):
    smb = np.zeros((2, 3), np.float32)
    smb[0, 0] = 9.96921e36
    ds = grid_dataset(topg=0.0, smb=smb)
    ds["transverse_mercator"] = ((), np.array(b"", dtype="S1"))
    ds.to_netcdf(tmp_path / "input.nc", encoding={"smb": {"_FillValue": None}})
    state = load(tmp_path)

    assert np.isnan(state.smb[0, 0]) and float(state.smb[1, 1]) == 0.0
    assert not hasattr(state, "transverse_mercator")


def test_an_unknown_type_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="inputs.local.type"):
        load(tmp_path, type="grib")


@pytest.mark.parametrize(
    "water_level, loaded, expected",
    [
        ({"include": False, "value": 0.0}, None, WATER_LEVEL_NO_OCEAN),
        ({"include": True, "value": -2.0}, None, -2.0),
        ({"include": True, "value": -2.0}, 7.0, 7.0),
    ],
)
def test_the_water_level_is_always_created(tmp_path, water_level, loaded, expected):
    fields = {"topg": 1.0}
    if loaded is not None:
        fields["water_level"] = loaded
    state = load(tmp_path, grid_dataset(**fields), water_level=water_level)

    np.testing.assert_array_equal(state.water_level, np.full((2, 3), expected))


def test_a_config_from_before_the_time_option_loads(tmp_path):
    grid_dataset(topg=0.0).expand_dims(time=[0.0, 10.0]).to_netcdf(
        tmp_path / "input.nc"
    )
    cfg = OmegaConf.merge({"core": {"folder_data": "."}, "inputs": DEFAULTS})
    del cfg.inputs.local["time"]
    state = State()
    state.original_cwd = tmp_path
    local.run(cfg, state)

    np.testing.assert_array_equal(state.topg, np.zeros((2, 3)))


def test_the_icemask_from_a_shapefile_is_a_tensor(tmp_path):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    gpd.GeoDataFrame(geometry=[box(-50.0, -50.0, 50.0, 150.0)]).to_file(
        tmp_path / "mask.shp"
    )
    icemask = {"include": True, "shapefile": "mask.shp", "invert": False}
    state = load(tmp_path, grid_dataset(topg=0.0), icemask=icemask)

    assert tf.is_tensor(state.icemask) and not isinstance(state.icemask, tf.Variable)
    np.testing.assert_array_equal(state.icemask, [[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
