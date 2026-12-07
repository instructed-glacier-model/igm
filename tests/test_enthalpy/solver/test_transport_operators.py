#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Analytical checks of thermal transport operators without solver coupling."""

import numpy as np
import pytest
import tensorflow as tf

from igm.processes.enthalpy.solver.horizontal.utils import compute_advection_upwind
from igm.processes.enthalpy.velocity import layer_flux_divergence, thermal_velocity
from igm.processes.iceflow.discretization.vertical.utils import apply_vertical_map
from igm.processes.thk.boundary import BoundaryConditions


@pytest.mark.parametrize("evolving", [False, True])
@pytest.mark.parametrize("shear", [0.0, 70.0])
@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("slope", ["godunov", "superbee"])
def test_relative_velocity_against_analytic_sheared_column(
    evolving, shear, axis, slope
):
    # u(x,z) = (20 + shear*z)*(1 + a*x), H=1000: integrate in z by hand.
    z = np.linspace(0.0, 1.0, 7, dtype=np.float32)
    integral = tf.constant(np.stack([z, 0.5 * z**2], axis=1))
    coordinates = np.indices((8, 24))[1 if axis == "x" else 0] * 100.0
    velocity = tf.constant(
        np.array([20.0, shear])[:, None, None] * (1.0 + 1e-4 * coordinates),
        tf.float32,
    )
    zero = tf.zeros_like(velocity)
    thk = tf.fill((8, 24), 1000.0)
    source = tf.fill(thk.shape, 0.5) if evolving else None
    IU = apply_vertical_map(integral, velocity if axis == "x" else zero)
    IV = apply_vertical_map(integral, velocity if axis == "y" else zero)
    divQ = layer_flux_divergence(
        IU,
        IV,
        tf.constant(z),
        thk,
        tf.constant(100.0),
        tf.constant(0.1),
        slope,
        0.0,
    )
    w = thermal_velocity(divQ, tf.constant(z), source, tf.fill(thk.shape, 0.2))
    cumulative = 20.0 * z + 0.5 * shear * z**2
    if evolving:
        expected = 0.1 * (z * (20.0 + 0.5 * shear) - cumulative) - 0.5 * z - 0.2
    else:
        expected = -0.1 * cumulative - 0.2
    interior = w.numpy()[:, 2:-2, 4:-4]
    np.testing.assert_allclose(
        interior, np.broadcast_to(expected[:, None, None], interior.shape), atol=2e-4
    )


@pytest.mark.parametrize("mode", ["zero", "symmetric", "periodic", "dirichlet"])
@pytest.mark.parametrize("blocked_face", [False, True])
def test_layer_divergence_against_hand_computed_boundary_fluxes(mode, blocked_face):
    z = np.array([0.0, 0.25, 0.7, 1.0], np.float32)
    integral = 20.0 * z + 35.0 * z**2
    IU = tf.constant(np.broadcast_to(integral[:, None, None], (4, 4, 6)))
    thk = tf.fill((4, 6), 1000.0)
    faces = np.ones((4, 7), bool)
    if blocked_face:
        faces[:, 2] = False
    ghost = tf.fill((4, 1), 200.0) if mode == "dirichlet" else None
    divergence = layer_flux_divergence(
        IU,
        tf.zeros_like(IU),
        tf.constant(z),
        thk,
        tf.constant(100.0),
        tf.constant(0.1),
        "godunov",
        0.0,
        BoundaryConditions(mode, mode, "symmetric", "symmetric"),
        tf.constant(faces),
        None,
        None,
        (ghost, ghost, None, None),
    )
    # Positive flow takes interior ice from the left, or the prescribed ghost.
    flux = np.full(7, 1000.0)
    if mode == "zero":
        flux[0] = 0.0
    elif mode == "symmetric":
        flux[0] = flux[-1] = 0.0
    elif mode == "dirichlet":
        flux[0] = 200.0
    if blocked_face:
        flux[2] = 0.0
    expected = integral[:, None, None] * np.diff(flux)[None, None] / 100.0
    np.testing.assert_allclose(
        divergence, np.broadcast_to(expected, divergence.shape), atol=2e-4
    )


@pytest.mark.parametrize("mode", ["zero", "symmetric", "periodic", "dirichlet"])
@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("speed", [-10.0, 10.0])
def test_horizontal_upwinding_uses_the_resolved_boundary(mode, axis, speed):
    values = np.arange(6, dtype=np.float32) * 10.0 + 100.0
    profile = values[None, None] if axis == "x" else values[None, :, None]
    E = tf.constant(np.broadcast_to(profile, (3, 6, 6)))
    velocity = tf.fill(E.shape, speed)
    zero = tf.zeros_like(E)
    ghosts = (None, None, None, None)
    if mode == "dirichlet":
        ghosts = (
            tf.fill((3, 6, 1), 50.0),
            tf.fill((3, 6, 1), 170.0),
            tf.fill((3, 1, 6), 50.0),
            tf.fill((3, 1, 6), 170.0),
        )
    rate = compute_advection_upwind(
        velocity if axis == "x" else zero,
        velocity if axis == "y" else zero,
        tf.eye(3),
        E,
        tf.constant(100.0),
        BoundaryConditions(mode, mode, mode, mode),
        None,
        None,
        ghosts,
    )
    gradient = np.full(6, 0.1)
    if speed > 0.0:
        neighbour = values[-1] if mode == "periodic" else values[0]
        if mode == "dirichlet":
            neighbour = 50.0
        gradient[0] = (values[0] - neighbour) / 100.0
    else:
        neighbour = values[0] if mode == "periodic" else values[-1]
        if mode == "dirichlet":
            neighbour = 170.0
        gradient[-1] = (neighbour - values[-1]) / 100.0
    expected = gradient[None, None] if axis == "x" else gradient[None, :, None]
    np.testing.assert_allclose(
        rate, np.broadcast_to(speed * expected, rate.shape), atol=1e-6
    )
