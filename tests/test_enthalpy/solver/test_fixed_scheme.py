#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Thermal upwinding is independent of the thickness transport scheme."""

import numpy as np
import pytest
import tensorflow as tf

from igm.processes.enthalpy.geometry import (
    initialize_enthalpy_geometry,
    update_enthalpy_geometry,
)
from igm.processes.enthalpy.solver.horizontal import update_horizontal
from igm.processes.enthalpy.velocity import layer_flux_divergence, thermal_velocity
from igm.processes.thk import thk
from igm.processes.thk.boundary import BoundaryConditions

from .helpers import record_transport_inputs
from .test_transport_coupling import SCHEMES, coupled


def prescribed_state(scheme, slope="superbee", smoothing=0.0):
    cfg, state = coupled(scheme, boundary="zero")
    cfg.processes.thk.slope_type = slope
    cfg.processes.thk.divflux_smooth_sigma = smoothing

    x, y = np.meshgrid(np.arange(32), np.arange(6))
    state.thk = tf.constant(1000.0 + 100.0 * np.sin(x / 5.0), tf.float32)
    dofs = np.array([20.0, 35.0, 60.0, 90.0], np.float32)[:, None, None]
    state.U = tf.constant(dofs * (1.0 + 0.1 * np.sin(x / 4.0)), tf.float32)
    state.V = tf.constant(dofs * (1.0 + 0.1 * np.cos(y / 2.0)), tf.float32)
    V_bar = state.iceflow.discr_v.V_bar
    state.ubar = tf.einsum("j,jkl->kl", V_bar, state.U)
    state.vbar = tf.einsum("j,jkl->kl", V_bar, state.V)
    state.E += tf.constant(100.0 * x + 200.0 * y, tf.float32)[None]

    # Prescribe identical geometry and forcing for every backend, without
    # advancing thickness with the different transport schemes.
    thk.initialize(cfg, state)
    initialize_enthalpy_geometry(cfg, state)
    record_transport_inputs(state)
    return cfg, state


@pytest.mark.parametrize("scheme", SCHEMES)
def test_all_thickness_schemes_give_the_same_thermal_transport(scheme):
    cfg, state = prescribed_state(scheme)
    reference_cfg, reference = prescribed_state("explicit")

    w, margin, x_mask, y_mask = update_enthalpy_geometry(cfg, state)
    w_reference, margin_ref, x_mask_ref, y_mask_ref = update_enthalpy_geometry(
        reference_cfg, reference
    )
    np.testing.assert_array_equal(w, w_reference)
    update_horizontal(cfg, state, margin, x_mask, y_mask)
    update_horizontal(reference_cfg, reference, margin_ref, x_mask_ref, y_mask_ref)
    np.testing.assert_array_equal(state.E, reference.E)


@pytest.mark.parametrize("slope", ["godunov", "minmod", "superbee"])
@pytest.mark.parametrize("smoothing", [0.0, 0.8])
def test_thickness_limiter_and_smoothing_do_not_change_thermal_fluxes(slope, smoothing):
    cfg, state = prescribed_state("explicit", slope, smoothing)
    reference_cfg, reference = prescribed_state("explicit")
    w, _, _, _ = update_enthalpy_geometry(cfg, state)
    w_reference, _, _, _ = update_enthalpy_geometry(reference_cfg, reference)
    np.testing.assert_array_equal(w, w_reference)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_horizontal_enthalpy_uses_both_velocity_components(scheme):
    cfg, state = prescribed_state(scheme)
    state.U = tf.zeros_like(state.U)
    state.V = tf.ones_like(state.V) * 10.0
    y = np.arange(6, dtype=np.float32)[:, None]
    state.E = tf.constant(np.broadcast_to(100.0 * y, state.E.shape))
    before = state.E.numpy()
    _, margin, x_mask, y_mask = update_enthalpy_geometry(cfg, state)
    update_horizontal(cfg, state, margin, x_mask, y_mask)
    # dE/dy = 100/100, v=10 and dt=0.1 give a change of -1.
    np.testing.assert_allclose(state.E.numpy()[:, 1:], before[:, 1:] - 1.0, atol=1e-6)


@pytest.mark.parametrize("evolving", [False, True])
def test_sheared_velocity_converges_at_first_order_in_space(evolving):
    errors = []
    z = np.linspace(0.0, 1.0, 11, dtype=np.float32)
    integral = 20.0 * z + 35.0 * z**2
    length = 3200.0
    wave_number = 2.0 * np.pi / length
    for nx in [32, 64, 128]:
        dx = length / nx
        x = (np.arange(nx) + 0.5) * dx
        H = 1000.0 + 100.0 * np.sin(wave_number * x)
        thk_field = tf.constant(np.broadcast_to(H[None], (4, nx)), tf.float32)
        IU = tf.constant(np.broadcast_to(integral[:, None, None], (11, 4, nx)))
        divQ = layer_flux_divergence(
            IU,
            tf.zeros_like(IU),
            tf.constant(z),
            thk_field,
            tf.constant(dx),
            BoundaryConditions("periodic", "periodic", "symmetric", "symmetric"),
        )
        source = tf.zeros_like(thk_field) if evolving else None
        w = thermal_velocity(divQ, tf.constant(z), source, tf.zeros_like(thk_field))
        coefficient = -integral
        if evolving:
            coefficient = z * integral[-1] - integral
        expected = coefficient[5] * 100.0 * wave_number * np.cos(wave_number * x)
        errors.append(np.sqrt(np.mean((w.numpy()[5, 1] - expected) ** 2)))

    assert 1.8 < errors[0] / errors[1] < 2.2
    assert 1.8 < errors[1] / errors[2] < 2.2
