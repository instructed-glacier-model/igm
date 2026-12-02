#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""GeoTIFF files written by write_tif."""

import numpy as np
import rasterio
import tensorflow as tf
from omegaconf import OmegaConf

from igm.common import State
from igm.outputs import write_tif


def test_one_north_up_file_per_field_and_save(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = OmegaConf.create(
        {"outputs": {"write_tif": {"vars_to_save": ["thk", "nope"]}}}
    )
    state = State()
    state.x = tf.constant([0.0, 100.0, 200.0])
    state.y = tf.constant([0.0, 100.0])
    state.t = tf.Variable(12.0)
    state.thk = tf.Variable(np.arange(6, dtype=np.float32).reshape(2, 3))
    state.saveresult = True

    write_tif.initialize(cfg, state)
    write_tif.run(cfg, state)

    with rasterio.open(tmp_path / "thk-000012.tif") as tif:
        np.testing.assert_array_equal(tif.read(1), np.flipud(state.thk.numpy()))
        assert tif.xy(1, 0) == (0.0, 0.0)
    assert not list(tmp_path.glob("nope*"))
