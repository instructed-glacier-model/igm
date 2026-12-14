#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

from typing import Optional

import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State

from .geometry import initialize_enthalpy_geometry, update_enthalpy_geometry
from .solver import update_horizontal, update_vertical
from .surface import compute_surface
from .temperature import compute_pa, compute_pmp, compute_temperature
from .utils import checks, initialize_enthalpy_fields


def initialize(cfg: DictConfig, state: State) -> None:
    """Initialize enthalpy module state variables."""

    # Do preliminary checks
    checks(cfg, state)

    # Initialize enthalpy fields
    initialize_enthalpy_fields(cfg, state)

    # Initialize enthalpy geometry
    initialize_enthalpy_geometry(cfg, state)

    # Last vertical update: the start time, or the first update without state.t
    state.tlast_vertical_update = None
    if hasattr(state, "t"):
        state.tlast_vertical_update = tf.Variable(state.t, trainable=False)


def vertical_update_dt(cfg: DictConfig, state: State) -> Optional[tf.Tensor]:
    """Time covered by the vertical update of this step (yr), None if not due.

    The vertical part is updated every vertical_update_freq years, over the
    time since its last update (every step, over state.dt, if 0). The
    bedrock_temperature module, solved together with it, follows the same schedule.
    """
    freq = cfg.processes.enthalpy.solver.vertical_update_freq
    if freq <= 0.0:
        return state.dt
    if state.tlast_vertical_update is None:
        state.tlast_vertical_update = tf.Variable(state.t, trainable=False)
    dt = state.t - state.tlast_vertical_update
    return dt if dt >= freq else None


def update(cfg: DictConfig, state: State) -> None:
    """Update enthalpy and derived fields."""
    if hasattr(state, "logger"):
        state.logger.info(f"Update ENTHALPY at time: {state.t.numpy()}")

    # Update enthalpy geometry
    w, margin, x_mask, y_mask = update_enthalpy_geometry(cfg, state)

    # Horizontal part (explicit), at every step for the CFL condition
    update_horizontal(cfg, state, margin, x_mask, y_mask)

    # Vertical part (implicit), every vertical_update_freq years
    dt = vertical_update_dt(cfg, state)
    if dt is not None:
        update_vertical(cfg, state, dt, w, margin)
        if getattr(state, "tlast_vertical_update", None) is not None:
            state.tlast_vertical_update.assign(state.t)


def finalize(cfg: DictConfig, state: State) -> None:
    pass


def compute_diagnostics(cfg: DictConfig, state: State, requested=None) -> None:
    E_s, T_s = compute_surface(cfg, state)
    E_pmp, T_pmp = compute_pmp(cfg, state)
    T, omega = compute_temperature(cfg, state, E_pmp)
    T_pa = compute_pa(cfg, state, T)
    T_pa_b = T_pa[0]

    computed = {
        "E_s": E_s,
        "T_s": T_s,
        "E_pmp": E_pmp,
        "T_pmp": T_pmp,
        "T": T,
        "omega": omega,
        "T_pa": T_pa,
        "T_pa_b": T_pa_b,
    }
    for var in requested if requested is not None else computed:
        setattr(state, var, computed[var])
