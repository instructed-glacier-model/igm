#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Ice columns on a small grid for the enthalpy solver, without the ice flow."""

import os
from types import SimpleNamespace

import numpy as np
import tensorflow as tf
from omegaconf import DictConfig

import igm
from igm.common import State
from igm.common.runner.configuration.loader import load_yaml_recursive
from igm.processes.enthalpy.solver.vertical import update_vertical
from igm.processes.enthalpy.surface import compute_surface
from igm.processes.enthalpy.temperature import compute_pmp, compute_temperature
from igm.processes.iceflow.discretization.vertical import VerticalDiscrs


def config(
    basis: str = "lagrange", nz_u: int = 4, nz_e: int = 21, vert_spacing: float = 1.0
) -> DictConfig:
    """Default configuration, with the given velocity basis and thermal levels."""

    cfg = load_yaml_recursive(os.path.join(igm.__path__[0], "conf"))
    cfg.processes.iceflow.numerics.basis_vertical = basis
    cfg.processes.iceflow.numerics.Nz = nz_u
    cfg.processes.enthalpy.numerics.Nz = nz_e
    cfg.processes.enthalpy.numerics.vert_spacing = vert_spacing

    return cfg


def column_state(
    cfg: DictConfig,
    T: np.ndarray,
    thk: float | np.ndarray = 1000.0,
    topg: float | np.ndarray = 0.0,
    U: float | np.ndarray = 0.0,
    V: float | np.ndarray = 0.0,
    basal_heat_flux: float = 0.0,
    shape: tuple[int, int] = (12, 12),
    dx: float = 1000.0,
    dt: float = 1.0,
) -> State:
    """Cold ice with the temperature profile `T` (°C, at the thermal levels), the
    surface at the temperature of its top level, and the velocity DOFs `U`, `V`."""

    discr = VerticalDiscrs[cfg.processes.iceflow.numerics.basis_vertical](cfg)
    nz_u = int(discr.V_bar.shape[0])
    nz_e = int(discr.enthalpy.zeta.shape[0])
    thermal = cfg.processes.enthalpy.thermal

    def field(value, dims):
        return tf.constant(np.broadcast_to(value, dims), tf.float32)

    state = State()
    state.iceflow = SimpleNamespace(discr_v=discr)
    state.thk = field(thk, shape)
    state.topg = field(topg, shape)
    state.usurf = state.topg + state.thk
    state.dx = tf.constant(dx)
    state.dX = field(dx, shape)
    state.dt = tf.constant(dt)
    state.t = tf.constant(0.0)
    state.U = field(U, (nz_u, *shape))
    state.V = field(V, (nz_u, *shape))

    T = np.broadcast_to(np.asarray(T, np.float32)[:, None, None], (nz_e, *shape))
    state.E = field(thermal.c_ice * (T + 273.15 - thermal.T_ref), T.shape)
    state.air_temp = field(T[-1:], (1, *shape))
    state.basal_heat_flux = field(basal_heat_flux, shape)
    state.h_water_till = field(0.0, shape)
    state.basal_melt_rate = field(0.0, shape)

    return state


def vertical_step(cfg: DictConfig, state: State) -> None:
    """One vertical enthalpy update on land, without strain or friction heating."""

    E_s, _ = compute_surface(cfg, state)
    E_pmp, _ = compute_pmp(cfg, state)
    zero = tf.zeros_like(state.thk)
    land = tf.zeros(state.thk.shape, tf.bool)
    update_vertical(cfg, state, tf.zeros_like(state.E), zero, E_pmp, E_s, land, zero)


def temperature(cfg: DictConfig, state: State) -> np.ndarray:
    """Temperature (°C) of the ice."""

    E_pmp, _ = compute_pmp(cfg, state)
    T, _ = compute_temperature(cfg, state, E_pmp)

    return T.numpy() - 273.15
