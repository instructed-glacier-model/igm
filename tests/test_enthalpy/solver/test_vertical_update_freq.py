"""The vertical part runs every vertical_update_freq years, horizontal advection every step."""

from copy import copy

import numpy as np
import pytest
import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State
from igm.processes.enthalpy import enthalpy
from igm.processes.enthalpy.geometry import update_enthalpy_geometry
from igm.processes.enthalpy.solver.horizontal import update_horizontal

from .helpers import column_state, config


def fixed_geometry(freq: float, U: float = 0.0) -> tuple[DictConfig, State]:
    """Warm, partly wet columns on a fixed grid, with heating and melt."""

    cfg = config(nz_e=11)
    del cfg.processes.thk
    del cfg.processes.bmb
    cfg.processes.enthalpy.solver.vertical_update_freq = freq
    state = column_state(
        cfg,
        np.linspace(-0.5, -20.0, 11),
        U=U,
        basal_heat_flux=0.2,
        shape=(6, 8),
        dx=100.0,
    )
    state.E += tf.constant(np.arange(8) * 500.0, tf.float32)[None, None]
    state.h_water_till = tf.constant(
        np.r_[np.zeros(4), np.full(4, 0.1)] * np.ones((6, 1)), tf.float32
    )
    state.tau_ref = tf.fill(state.thk.shape, 0.1)
    enthalpy.initialize(cfg, state)
    return cfg, state


def step(cfg: DictConfig, state: State, it: int, t: float, dt: float) -> None:
    """One enthalpy update ending at model time t."""

    state.it = it
    state.t = tf.constant(t)
    state.dt = tf.constant(dt)
    enthalpy.update(cfg, state)


def test_update_over_the_elapsed_time_equals_one_long_step():
    cfg, state = fixed_geometry(1.0)
    E_initial = state.E.numpy()
    for it in range(1, 4):
        step(cfg, state, it, 0.25 * it, 0.25)
        np.testing.assert_array_equal(state.E, E_initial)
    step(cfg, state, 4, 1.0, 0.25)

    cfg_long, long = fixed_geometry(0.0)
    step(cfg_long, long, 1, 1.0, 1.0)

    assert np.abs(state.E.numpy() - E_initial).max() > 1.0
    assert np.abs(state.basal_melt_rate.numpy()).max() > 0.0
    np.testing.assert_allclose(state.E, long.E, rtol=1e-6)
    np.testing.assert_allclose(state.basal_melt_rate, long.basal_melt_rate, rtol=1e-6)


def test_steps_between_updates_only_advect_horizontally():
    cfg, state = fixed_geometry(5.0, U=50.0)
    state.basal_melt_rate = tf.fill(state.thk.shape, 0.3)
    state.it = 1
    state.t = tf.constant(0.5)
    state.dt = tf.constant(0.5)
    E_before = state.E.numpy()
    reference = copy(state)
    _, margin, x_mask, y_mask = update_enthalpy_geometry(cfg, reference)
    update_horizontal(cfg, reference, margin, x_mask, y_mask)

    enthalpy.update(cfg, state)

    assert np.abs(reference.E.numpy() - E_before).max() > 1.0
    np.testing.assert_array_equal(state.E, reference.E)
    np.testing.assert_array_equal(state.basal_melt_rate, 0.3)


@pytest.mark.parametrize("freq", [float("nan"), float("inf")])
def test_vertical_update_freq_is_finite(freq):
    cfg = config(nz_e=11)
    del cfg.processes.thk
    cfg.processes.enthalpy.solver.vertical_update_freq = freq
    state = column_state(cfg, np.full(11, -10.0), shape=(4, 4))
    with pytest.raises(ValueError, match="vertical_update_freq must be finite"):
        enthalpy.initialize(cfg, state)
