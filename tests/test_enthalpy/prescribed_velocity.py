#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Prescribed grid-relative velocity for standalone enthalpy benchmarks."""

from contextlib import AbstractContextManager
from typing import Optional, Tuple
from unittest import mock

import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State
from igm.processes.enthalpy import enthalpy
from igm.processes.enthalpy.geometry import update_enthalpy_geometry
from igm.processes.iceflow.discretization.vertical.utils import apply_vertical_map


def prescribed_vertical_velocity() -> AbstractContextManager:
    """Use the benchmark's prescribed W as velocity relative to thermal levels."""

    def velocity(
        cfg: DictConfig, state: State
    ) -> Tuple[tf.Tensor, tf.Tensor, Optional[tf.Tensor], Optional[tf.Tensor]]:
        _, margin, x_mask, y_mask = update_enthalpy_geometry(cfg, state)
        V_U_to_E = state.iceflow.discr_v.enthalpy.V_U_to_E
        w = apply_vertical_map(V_U_to_E, state.W)
        w = tf.where(margin, 0.0, w)
        return w, margin, x_mask, y_mask

    return mock.patch.object(enthalpy, "update_enthalpy_geometry", velocity)
