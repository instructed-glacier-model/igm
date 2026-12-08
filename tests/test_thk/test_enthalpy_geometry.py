"""Thickness records transport inputs; enthalpy prepares its own geometry."""

import numpy as np
import pytest
import tensorflow as tf

from igm.processes.enthalpy.geometry import (
    initialize_enthalpy_geometry,
    update_enthalpy_geometry,
)
from igm.processes.thk import thk
from igm.processes.thk.sources import mass_balance
from tests.test_enthalpy.solver.test_transport_coupling import SCHEMES, coupled


@pytest.mark.parametrize("scheme", SCHEMES)
def test_thickness_records_actual_transport_inputs(scheme):
    cfg, state = coupled(scheme)
    for speed, accumulation, basal_balance in [(30.0, 0.7, -0.2), (70.0, 1.0, -0.1)]:
        state.U = tf.ones_like(state.U) * speed
        state.ubar = tf.ones_like(state.thk) * speed
        state.smb = tf.ones_like(state.thk) * accumulation
        state.bmb = tf.ones_like(state.thk) * basal_balance
        previous = state.thk.numpy()
        thk.update(cfg, state)
        np.testing.assert_array_equal(state.thk_prev, previous)
        np.testing.assert_allclose(state.mass_balance, accumulation + basal_balance)
        assert state.thk_active_mask_prev is None
        assert not hasattr(state, "enthalpy_U")
        w, _, _, _ = update_enthalpy_geometry(cfg, state)
        w = w.numpy()
        np.testing.assert_allclose(w[-1], -accumulation, atol=1e-6)


def _remove_thermal_fields(state):
    for name in list(vars(state)):
        if name.startswith("enthalpy_") or name in ("E", "U", "V", "smb"):
            delattr(state, name)


def test_thickness_initialization_needs_no_enthalpy_or_velocity_fields():
    cfg, state = coupled()
    _remove_thermal_fields(state)
    thk.initialize(cfg, state)
    assert not any(name.startswith("enthalpy_") for name in vars(state))
    for field in ("E", "U", "V", "smb"):
        assert not hasattr(state, field)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_thickness_only_has_no_thermal_preparation(scheme):
    cfg, state = coupled(scheme)
    del cfg.processes.enthalpy
    _remove_thermal_fields(state)
    thk.initialize(cfg, state)
    thk.update(cfg, state)
    assert not any(name.startswith("enthalpy_") for name in vars(state))


def test_recorded_source_survives_mutation_and_ordinary_queries():
    cfg, state = coupled()
    del cfg.processes.bmb
    thk.initialize(cfg, state)
    initialize_enthalpy_geometry(cfg, state)
    state.U = tf.Variable(tf.ones_like(state.U) * 30.0)
    state.ubar = tf.ones_like(state.thk) * 30.0
    state.smb = tf.ones_like(state.thk) * 0.7
    thk.update(cfg, state)
    w, _, _, _ = update_enthalpy_geometry(cfg, state)
    w = w.numpy()
    state.U.assign(state.U * 2.0)  # Enthalpy reads the current velocities directly.
    state.smb = state.smb * 3.0
    np.testing.assert_allclose(mass_balance(state), 2.1)
    np.testing.assert_allclose(state.mass_balance, 0.7)
    w_updated, _, _, _ = update_enthalpy_geometry(cfg, state)
    np.testing.assert_allclose(w_updated, w, atol=1e-4)


@pytest.mark.parametrize("scheme", ["explicit", "implicit"])
@pytest.mark.parametrize("speed", [0.0, 80.0])
def test_heat_uses_the_active_domain_that_evolved_geometry(scheme, speed):
    from igm.processes.enthalpy.solver.horizontal.horizontal import update_horizontal

    cfg, state = coupled(scheme)
    cfg.processes.thk.domain.constraints = [{"method": "grounded"}]
    state.water_level = tf.constant(0.0)
    # Initially grounded at H=1000 m; melting takes the interior below flotation.
    state.topg = tf.fill(state.thk.shape, -999.0 * cfg.processes.thk.ratio_density)
    state.U = tf.ones_like(state.U) * speed
    state.ubar = tf.ones_like(state.thk) * speed
    state.smb = tf.zeros_like(state.thk)
    state.bmb = tf.fill(state.thk.shape, -2.0)
    state.dt = tf.constant(1.0)
    state.E += tf.cast(tf.range(32)[None, None, :], tf.float32) * 100.0
    thk.initialize(cfg, state)
    assert state.thk_active_mask.numpy().all()
    thk.update(cfg, state)
    assert not state.thk_active_mask.numpy()[:, 3:-3].any()
    w, margin, x_mask, y_mask = update_enthalpy_geometry(cfg, state)
    assert not margin.numpy().any()

    # Thermal coordinates moved with the source and faces used BEFORE the
    # grounding-line crossing, rather than with the mask for the next step.
    np.testing.assert_array_equal(state.mass_balance, -2.0)
    assert x_mask.numpy().all()
    assert y_mask.numpy().all()
    w = w.numpy()
    np.testing.assert_allclose(w[-1, :, 4:-4], 0.0, atol=1e-5)
    before = state.E.numpy()
    update_horizontal(cfg, state, margin, x_mask, y_mask)
    np.testing.assert_allclose(
        state.E.numpy()[:, :, 4:-4] - before[:, :, 4:-4], -speed, atol=0.01
    )


def test_recorded_source_matches_the_dtype_used_by_transport():
    cfg, state = coupled("implicit")
    del cfg.processes.bmb
    state.smb = tf.fill(state.thk.shape, tf.constant(0.123456789012, tf.float64))
    thk.initialize(cfg, state)
    initialize_enthalpy_geometry(cfg, state)
    thk.update(cfg, state)
    assert state.mass_balance.dtype == state.thk.dtype
    assert mass_balance(state).dtype == tf.float64
    w, _, _, _ = update_enthalpy_geometry(cfg, state)
    np.testing.assert_allclose(w[-1], -np.float32(0.123456789012), atol=1e-8)


def test_reinitialization_requires_a_new_thickness_step():
    cfg, state = coupled()
    thk.initialize(cfg, state)
    with pytest.raises(
        RuntimeError, match="thk.update must run before enthalpy.update"
    ):
        update_enthalpy_geometry(cfg, state)
