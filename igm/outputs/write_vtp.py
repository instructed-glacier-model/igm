#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Write fields on the ice surface, and particle trajectories, to VTK .vtp files."""

import os
import shutil
from typing import TYPE_CHECKING

import numpy as np
import tensorflow as tf
from omegaconf import DictConfig

from igm.common.core import State
from igm.outputs.local import compute_speeds

if TYPE_CHECKING:
    import pyvista


def initialize(cfg: DictConfig, state: State) -> None:
    reset_folder("vtp")
    if "particles" in cfg.processes:
        reset_folder("trajectories")

    surface(state, state.topg, "topg", state.topg).save(os.path.join("vtp", "topg.vtp"))


def run(cfg: DictConfig, state: State) -> None:
    if not state.saveresult:
        return

    names = cfg.outputs.write_vtp.vars_to_save
    year = f"{int(state.t.numpy()):06d}"

    compute_speeds(state, names)
    for name in names:
        if hasattr(state, name):
            path = os.path.join("vtp", f"{name}-{year}.vtp")
            surface(state, state.usurf, name, getattr(state, name)).save(path)

    if "particles" in cfg.processes:
        path = os.path.join("trajectories", f"traj-{year}.vtp")
        trajectories(state).save(path)


def reset_folder(folder: str) -> None:
    shutil.rmtree(folder, ignore_errors=True)
    os.mkdir(folder)


def surface(
    state: State, elevation: tf.Tensor, name: str, field: tf.Tensor
) -> "pyvista.PolyData":
    """Triangulated surface at `elevation` (where X > 0), carrying `field`."""

    import pyvista as pv

    mask = state.X > 0
    points = np.stack(
        [state.X[mask].numpy(), state.Y[mask].numpy(), elevation[mask].numpy()],
        axis=1,
    )
    cloud = pv.PolyData(points)
    cloud[name] = field[mask].numpy()
    return cloud.delaunay_2d()


def trajectories(state: State) -> "pyvista.PolyData":
    """Particles as a point cloud, with all their attributes."""

    import pyvista as pv

    x = state.particle["x"].numpy() + state.x[0].numpy()
    y = state.particle["y"].numpy() + state.y[0].numpy()
    cloud = pv.PolyData(np.stack([x, y, state.particle["z"].numpy()], axis=1))
    for key, values in state.particle.items():
        cloud[key] = values.numpy()
    return cloud
