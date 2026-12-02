#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""What a save holds: the attributes of its variables, and the speeds it computes."""

import numpy as np
import pytest
import tensorflow as tf
import xarray as xr

from igm.common import State

from .helpers import initialize_output, save


def saved(tmp_path, state, cfg):
    save(cfg, state, 0.0, last=True)
    return xr.load_dataset(tmp_path / "output.nc")


def test_variables_are_described_by_the_registry(tmp_path):
    cfg, state = initialize_output(tmp_path, vars_to_save=["thk", "T", "unlisted"])
    state.unlisted = tf.Variable(tf.zeros((2, 3)))
    ds = saved(tmp_path, state, cfg)

    assert ds.thk.attrs == {"long_name": "Ice thickness", "units": "m"}
    assert ds["T"].attrs == {"long_name": "Ice temperature", "units": "K"}
    assert ds.unlisted.attrs == {}
    assert ds.x.attrs == {"long_name": "x coordinate", "units": "m", "axis": "X"}
    assert ds.time.attrs == {"long_name": "Time", "units": "yr", "axis": "T"}


def test_an_alias_is_described_as_its_variable(tmp_path, monkeypatch):
    monkeypatch.setitem(State._aliases, "ice_thickness", "thk")
    cfg, state = initialize_output(tmp_path, vars_to_save=["ice_thickness"])
    ds = saved(tmp_path, state, cfg)

    assert ds.ice_thickness.attrs == {"long_name": "Ice thickness", "units": "m"}


def test_speeds_are_computed_from_their_components(tmp_path):
    cfg, state = initialize_output(tmp_path, vars_to_save=["velbar_mag", "velsurf_mag"])
    state.ubar = tf.Variable(tf.fill((2, 3), 3.0))
    state.vbar = tf.Variable(tf.fill((2, 3), 4.0))
    ds = saved(tmp_path, state, cfg)

    np.testing.assert_allclose(ds.velbar_mag, 5.0)
    assert ds.velbar_mag.attrs["units"] == "m yr-1"
    assert "velsurf_mag" not in ds  # no surface velocity in the state


def test_fields_that_are_not_2d_or_3d_are_rejected(tmp_path):
    cfg, state = initialize_output(tmp_path, vars_to_save=["dt"])
    state.dt = tf.Variable(1.0)
    with pytest.raises(ValueError, match="'dt'"):
        save(cfg, state, 0.0)
