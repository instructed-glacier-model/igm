#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Derive the fields that the inputs lack: grid, thk, topg or usurf, water_level."""

from typing import Optional

import tensorflow as tf
from omegaconf import DictConfig

from igm.common.core import State
from igm.processes.thk.masks import WATER_LEVEL_NO_OCEAN


def complete_data(state: State, water_level: Optional[DictConfig] = None) -> None:
    """Add the missing fields as tensors, like every input field.

    `water_level` (include, value) sets a uniform sea or lake level; otherwise the
    domain has no ocean (see igm.processes.thk.masks). Loaded fields are kept.
    """

    if not hasattr(state, "topg") and not hasattr(state, "usurf"):
        raise ValueError("The inputs must hold 'topg' or 'usurf'.")

    if not hasattr(state, "X"):
        state.X, state.Y = tf.meshgrid(state.x, state.y)
    if not hasattr(state, "dx"):
        state.dx = state.x[1] - state.x[0]
    if not hasattr(state, "dX"):
        state.dX = tf.ones_like(state.X) * state.dx

    if hasattr(state, "thk"):
        # Negative thicknesses (interpolation artefacts) make the ice flow fail
        state.thk = tf.maximum(state.thk, 0.0)
    else:
        state.thk = tf.zeros((state.y.shape[0], state.x.shape[0]))

    if not hasattr(state, "topg"):
        state.topg = state.usurf - state.thk
    if not hasattr(state, "usurf"):
        state.usurf = state.topg + state.thk

    if not hasattr(state, "water_level"):
        level = WATER_LEVEL_NO_OCEAN
        if getattr(water_level, "include", False):
            level = water_level.value
        state.water_level = tf.ones_like(state.topg) * tf.cast(level, state.topg.dtype)
