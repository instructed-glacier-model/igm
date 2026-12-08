"""Exclude advection and strain heating in ice-free columns and next to thin ice."""

from copy import copy

import numpy as np
import pytest
import tensorflow as tf

from igm.processes.enthalpy.geometry import (
    initialize_enthalpy_geometry,
    update_enthalpy_geometry,
)
from igm.processes.enthalpy.solver.horizontal.horizontal import update_horizontal
from igm.processes.enthalpy.solver.solver import update_enthalpy
from igm.processes.enthalpy.solver.vertical.vertical import update_vertical
from igm.processes.enthalpy.surface import compute_surface
from igm.processes.enthalpy.temperature import compute_pmp
from igm.processes.enthalpy.utils.masks import enthalpy_margin_mask
from igm.processes.thk import thk
from igm.processes.thk.boundary import BoundaryConditions

from .helpers import record_transport_inputs
from .test_transport_coupling import coupled


@pytest.mark.parametrize(
    "periodic_x,periodic_y", [(False, False), (True, False), (True, True)]
)
def test_eight_neighbour_margin_against_independent_loop(periodic_x, periodic_y):
    H = np.full((5, 6), 500.0, np.float32)
    H[0, 0] = 0.0
    H[3, 3] = 50.0
    expected = H <= 0.0
    ny, nx = H.shape
    for j in range(ny):
        for i in range(nx):
            for dj in (-1, 0, 1):
                for di in (-1, 0, 1):
                    if di == dj == 0:
                        continue
                    jj, ii = j + dj, i + di
                    if periodic_y:
                        jj %= ny
                    if periodic_x:
                        ii %= nx
                    if 0 <= jj < ny and 0 <= ii < nx and H[jj, ii] < 100.0:
                        expected[j, i] = True
    b = BoundaryConditions(
        *(["periodic"] * 2 if periodic_x else ["zero"] * 2),
        *(["periodic"] * 2 if periodic_y else ["zero"] * 2)
    )
    np.testing.assert_array_equal(
        enthalpy_margin_mask(tf.constant(H), tf.constant(H), 100.0, b), expected
    )
    assert not expected[3, 3]  # A thin positive column alone is not its own neighbour.


@pytest.mark.parametrize("limit", [0.0, -1.0, float("inf"), float("nan")])
def test_margin_limit_is_positive_and_finite(limit):
    cfg, state = coupled()
    cfg.processes.enthalpy.solver.margin_ice_thickness_limit = limit
    with pytest.raises(ValueError, match="finite and positive"):
        initialize_enthalpy_geometry(cfg, state)


def test_margin_covers_newly_filled_cells_and_the_previous_front():
    cfg, state = coupled()
    state.thk = tf.constant(
        np.broadcast_to(np.r_[np.full(15, 500.0), np.zeros(17)], (6, 32)), tf.float32
    )
    thk.initialize(cfg, state)
    record_transport_inputs(state)
    state.thk = tf.constant(
        np.broadcast_to(np.r_[np.full(17, 500.0), np.zeros(15)], (6, 32)), tf.float32
    )
    _, mask, _, _ = update_enthalpy_geometry(cfg, state)
    mask = mask.numpy()
    assert not mask[3, 13]
    assert mask[3, 14:18].all()  # old front, promoted columns and new front


def test_both_advections_are_excluded_at_the_margin():
    cfg, state = coupled()
    state.thk = tf.constant(
        np.broadcast_to(np.r_[np.full(15, 500.0), np.zeros(17)], (6, 32)), tf.float32
    )
    state.U = tf.ones_like(state.U) * 80.0
    state.E += tf.constant(np.arange(32) * 100.0, tf.float32)[None, None]
    thk.initialize(cfg, state)
    record_transport_inputs(state)
    w, margin, x_mask, y_mask = update_enthalpy_geometry(cfg, state)
    excluded = margin.numpy()
    w = w.numpy()
    np.testing.assert_array_equal(w[:, excluded], 0.0)
    np.testing.assert_allclose(w[-1, ~excluded], -0.7, atol=1e-6)
    before = state.E.numpy()
    update_horizontal(cfg, state, margin, x_mask, y_mask)
    np.testing.assert_array_equal(state.E.numpy()[:, excluded], before[:, excluded])
    assert np.max(np.abs(state.E.numpy()[:, :, 3:12] - before[:, :, 3:12])) > 1.0


def test_margin_excludes_strain_heating_but_keeps_the_column_solve():
    cfg, state = coupled()
    H = np.full(state.thk.shape, 500.0, np.float32)
    H[3, 15] = 5.0
    state.thk = tf.constant(H)
    thk.initialize(cfg, state)
    record_transport_inputs(state)
    reference = copy(state)
    E_pmp, _ = compute_pmp(cfg, state)
    E_s, _ = compute_surface(cfg, state)
    zero2 = tf.zeros_like(state.thk)
    zero3 = tf.zeros_like(state.E)
    ocean = tf.zeros_like(state.thk, dtype=tf.bool)
    heating = tf.ones_like(state.E) * 0.05
    w, margin, _, _ = update_enthalpy_geometry(cfg, state)
    update_vertical(cfg, reference, zero3, zero2, E_pmp, E_s, ocean, zero2, w, margin)
    update_vertical(cfg, state, heating, zero2, E_pmp, E_s, ocean, zero2, w, margin)
    margin = margin.numpy()
    np.testing.assert_array_equal(
        state.E.numpy()[:, margin], reference.E.numpy()[:, margin]
    )
    assert np.max(state.E.numpy()[:, ~margin] - reference.E.numpy()[:, ~margin]) > 1.0
    np.testing.assert_allclose(
        state.E.numpy()[-1, margin], E_s.numpy()[margin], atol=0.01
    )


@pytest.mark.parametrize("air_temperature", [-25.0, -130.0])
def test_ice_free_columns_retain_surface_enthalpy_and_zero_melt(air_temperature):
    cfg, state = coupled()
    state.thk = tf.zeros_like(state.thk)
    state.air_temp = tf.ones_like(state.air_temp) * air_temperature
    thk.initialize(cfg, state)
    record_transport_inputs(state)
    E_pmp, _ = compute_pmp(cfg, state)
    E_s, _ = compute_surface(cfg, state)
    zero2 = tf.zeros_like(state.thk)
    ocean = tf.ones_like(state.thk, dtype=tf.bool)
    w, margin, x_mask, y_mask = update_enthalpy_geometry(cfg, state)
    update_enthalpy(
        cfg,
        state,
        tf.ones_like(state.E),
        zero2,
        E_pmp,
        E_s,
        ocean,
        E_pmp[0],
        w,
        margin,
        x_mask,
        y_mask,
    )
    thermal = cfg.processes.enthalpy.thermal
    expected = tf.maximum(E_s, thermal.c_ice * (thermal.T_min - thermal.T_ref))
    np.testing.assert_array_equal(state.E, tf.broadcast_to(expected, state.E.shape))
    np.testing.assert_array_equal(state.basal_melt_rate, 0.0)


def test_classical_upwinding_is_exact_for_linear_enthalpy_and_variable_velocity():
    cfg, state = coupled()
    x = np.arange(32, dtype=np.float32) * 100.0
    u = 10.0 + 0.01 * x
    state.U = tf.ones_like(state.U) * tf.constant(u)[None, None]
    state.E = tf.ones_like(state.E) * tf.constant(-50000.0 + 2.0 * x)[None, None]
    record_transport_inputs(state)
    before = state.E.numpy()
    _, margin, x_mask, y_mask = update_enthalpy_geometry(cfg, state)
    update_horizontal(cfg, state, margin, x_mask, y_mask)
    np.testing.assert_allclose(
        state.E.numpy()[:, :, 1:-1],
        before[:, :, 1:-1] - float(state.dt) * 2.0 * u[None, None, 1:-1],
        atol=0.005,
    )


def test_filled_hole_is_excluded_even_without_ice_free_neighbours():
    cfg, state = coupled()
    old = np.full(state.thk.shape, 500.0, np.float32)
    old[3, 15] = 0.0
    state.thk = tf.constant(old)
    record_transport_inputs(state)
    state.thk = tf.fill(state.thk.shape, 500.0)
    _, mask, _, _ = update_enthalpy_geometry(cfg, state)
    assert mask.numpy()[3, 15]
    assert not enthalpy_margin_mask(
        state.thk, state.thk, 10.0, state.enthalpy_geometry.options["boundaries"]
    ).numpy()[3, 15]
