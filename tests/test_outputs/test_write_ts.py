#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""The time series of ice volume and glaciated area."""

import numpy as np
import tensorflow as tf
from netCDF4 import Dataset
from omegaconf import OmegaConf

from igm.common import State
from igm.outputs import write_ts


def test_each_save_appends_one_record(tmp_path):
    cfg = OmegaConf.create(
        {"outputs": {"write_ts": {"output_file": str(tmp_path / "ts.nc")}}}
    )
    state = State()
    state.dx = tf.Variable(100.0)
    state.t = tf.Variable(0.0)
    state.thk = tf.Variable(tf.zeros((2, 3)))
    state.saveresult = True

    write_ts.initialize(cfg, state)
    for t in (0.0, 1.0, 2.0):
        state.t.assign(t)
        state.thk.assign(tf.fill((2, 3), t))
        write_ts.run(cfg, state)

    with Dataset(tmp_path / "ts.nc") as nc:
        np.testing.assert_allclose(nc["time"][:], [0.0, 1.0, 2.0])
        np.testing.assert_allclose(nc["vol"][:], [0.0, 6e-5, 12e-5], rtol=1e-6)
        np.testing.assert_allclose(nc["area"][:], [0.0, 0.0, 0.06], rtol=1e-6)
        assert nc["vol"].units == "km3" and nc["time"].axis == "T"
