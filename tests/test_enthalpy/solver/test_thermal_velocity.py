#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Vertical velocity of the ice relative to the thermal levels."""

import numpy as np
import pytest
import tensorflow as tf
from omegaconf import DictConfig

from igm.processes.enthalpy.geometry import update_enthalpy_geometry
from igm.processes.iceflow.discretization.vertical import VerticalDiscrs
from igm.processes.iceflow.discretization.vertical.vertical import VerticalDiscr
from igm.processes.thk import thk as thk_module
from igm.processes.thk.masks import WATER_LEVEL_NO_OCEAN

from .helpers import (
    column_state,
    config,
    record_transport_inputs,
    temperature,
    vertical_step,
)

BASES = [("lagrange", 4), ("molho", 2), ("legendre", 4), ("ssa", 1)]


def discretization(cfg: DictConfig) -> VerticalDiscr:
    return VerticalDiscrs[cfg.processes.iceflow.numerics.basis_vertical](cfg)


def profile(
    cfg: DictConfig, base: float | np.ndarray, surface: float | np.ndarray
) -> np.ndarray:
    """Velocity DOFs, shape (Nz_U, 1, nx), of the shearing profile
    u(ζ) = base + (surface - base) (1 - (1 - ζ)^4), base and surface along x."""
    zeta = np.linspace(0.0, 1.0, 101, dtype=np.float32)
    phi = [f(tf.constant(zeta)).numpy() for f in discretization(cfg).basis_fct]
    phi = np.stack(phi, axis=1)
    constant = np.linalg.lstsq(phi, np.ones_like(zeta), rcond=None)[0]
    shear = np.linalg.lstsq(phi, 1.0 - (1.0 - zeta) ** 4, rcond=None)[0]
    base, surface = np.atleast_1d(base), np.atleast_1d(surface)
    dofs = np.outer(constant, base) + np.outer(shear, surface - base)
    return dofs[:, None, :].astype(np.float32)


@pytest.mark.parametrize("basis, nz_u", BASES)
def test_the_velocity_integral_is_exact_at_the_thermal_levels(basis, nz_u):
    cfg = config(basis, nz_u, nz_e=12, vert_spacing=4.0)
    discr = discretization(cfg)
    dofs = np.random.default_rng(0).normal(50.0, 20.0, nz_u).astype(np.float32)

    zeta = np.linspace(0.0, 1.0, 20001)
    phi = [f(tf.constant(zeta, tf.float32)).numpy() for f in discr.basis_fct]
    u = np.asarray(dofs, np.float64) @ np.asarray(phi, np.float64)
    integral = np.concatenate(
        [[0.0], np.cumsum(0.5 * (u[1:] + u[:-1]) * np.diff(zeta))]
    )
    expected = np.interp(discr.enthalpy.zeta.numpy(), zeta, integral)

    computed = discr.enthalpy.V_U_to_E_int.numpy() @ dofs
    np.testing.assert_allclose(computed, expected, atol=1.0e-4 * np.abs(dofs).max())


@pytest.mark.parametrize("slope", [0.0, 0.01, -0.01])
@pytest.mark.parametrize("flow", ["x", "-x", "y"])
@pytest.mark.parametrize("shear", [False, True])
def test_a_stationary_slab_keeps_its_temperature(slope, flow, shear):
    # Constant thickness and uniform flow over a sloping bed: the ice follows
    # the thermal levels, so a profile in conductive balance does not change.
    cfg = config()
    ny, nx, dx = 12, 12, 1000.0
    x, y = np.meshgrid(np.arange(nx) * dx, np.arange(ny) * dx)
    gradient = -0.02  # K m^-1
    zeta = np.linspace(0.0, 1.0, cfg.processes.enthalpy.numerics.Nz)
    speed = profile(cfg, 40.0, 100.0) if shear else 100.0
    U = {"x": speed, "-x": -speed, "y": 0.0}[flow]
    V = speed if flow == "y" else 0.0
    state = column_state(
        cfg,
        -5.0 + gradient * 1000.0 * zeta,
        topg=slope * (y if flow == "y" else x),
        U=U,
        V=V,
        basal_heat_flux=-cfg.processes.enthalpy.thermal.k_ice * gradient,
        shape=(ny, nx),
    )
    T = temperature(cfg, state)

    interior = (slice(None), slice(3, -3), slice(3, -3))
    record_transport_inputs(state)
    w, _, _, _ = update_enthalpy_geometry(cfg, state)
    np.testing.assert_array_equal(w[interior], 0.0)
    vertical_step(cfg, state)
    np.testing.assert_allclose(
        temperature(cfg, state)[interior], T[interior], atol=1e-4
    )


@pytest.mark.parametrize("basis, nz_u", [("lagrange", 4), ("molho", 2)])
@pytest.mark.parametrize("floating", [False, True])
def test_the_velocity_is_minus_the_melt_at_the_base_and_minus_the_smb_at_the_top(
    basis, nz_u, floating
):
    # A thickness step of the thk process, then the thermal velocity: the ice
    # crosses the base at the melt rate and the surface at the mass balance.
    cfg = config(basis, nz_u, nz_e=10, vert_spacing=4.0)
    ny, nx, dx = 6, 60, 100.0
    x = np.arange(nx) * dx
    thk = np.tile(300.0 + 200.0 * np.sin(np.pi * x / x[-1]), (ny, 1))
    surface, base = 30.0 + 120.0 * x / x[-1], 10.0 + 40.0 * x / x[-1]
    U = profile(cfg, base, surface)
    state = column_state(
        cfg,
        np.full(10, -10.0),
        thk=thk,
        topg=-2000.0 if floating else 100.0,
        U=U,
        shape=(ny, nx),
        dx=dx,
        dt=0.5,
    )
    discr = state.iceflow.discr_v
    state.ubar = tf.einsum("j,jkl->kl", discr.V_bar, state.U)
    state.vbar = tf.zeros_like(state.ubar)
    state.smb = tf.fill((ny, nx), 0.7)
    state.bmb = tf.fill((ny, nx), -0.2)
    state.water_level = tf.constant(0.0 if floating else WATER_LEVEL_NO_OCEAN)
    state.it = 0
    thk_module.initialize(cfg, state)
    thk_module.update(cfg, state)

    record_transport_inputs(state)
    w, _, _, _ = update_enthalpy_geometry(cfg, state)
    w = w.numpy()
    np.testing.assert_allclose(w[0], -0.2, atol=1.0e-6)
    np.testing.assert_allclose(w[-1, :, 3:-3], -0.7, atol=1.0e-3)


def test_plug_flow_follows_the_mean_thickness_transport():
    cfg = config()
    ny, nx = 8, 30
    U = np.tile(np.linspace(10.0, 80.0, nx), (cfg.processes.iceflow.numerics.Nz, ny, 1))
    state = column_state(cfg, np.full(21, -10.0), U=U, shape=(ny, nx), dx=200.0)
    state.basal_melt_rate = tf.fill((ny, nx), 0.3)

    # Converging plug flow has no shear flux. Its mean flux moves thickness
    # and thermal levels together, leaving only the basal melt correction.
    record_transport_inputs(state)
    w, _, _, _ = update_enthalpy_geometry(cfg, state)
    np.testing.assert_allclose(w, -0.3, atol=1e-4)


def stretching_error(nz: int, stretch: bool) -> float:
    """Largest temperature error after 0.1 yr of a column thickened from 1000 m to
    1010 m by accumulation, with no flow: the ice does not move, so its linear,
    conductive profile T(z) stays, prolonged to the new surface."""

    cfg = config(nz_e=nz)
    gradient, T_base = -0.02, -5.0
    zeta = np.linspace(0.0, 1.0, nz)
    state = column_state(
        cfg,
        T_base + gradient * 1000.0 * zeta,
        thk=1010.0,
        basal_heat_flux=-cfg.processes.enthalpy.thermal.k_ice * gradient,
        shape=(3, 3),
        dt=0.1,
    )
    if stretch:
        state.it = 0
        state.water_level = tf.constant(WATER_LEVEL_NO_OCEAN)
        state.ubar = tf.zeros_like(state.thk)
        state.vbar = tf.zeros_like(state.thk)
        thk_module.initialize(cfg, state)
        state.smb = tf.fill((3, 3), 100.0)
    state.air_temp = tf.fill((1, 3, 3), T_base + gradient * 1010.0)
    vertical_step(cfg, state)

    exact = T_base + gradient * 1010.0 * zeta
    return float(np.abs(temperature(cfg, state)[:, 1, 1] - exact).max())


def test_stretching_levels_carry_the_temperature_with_first_order_accuracy():
    errors = [stretching_error(nz, stretch=True) for nz in (16, 32, 64)]

    assert errors[0] < 0.01
    assert 1.6 < errors[0] / errors[1] < 2.4 and 1.6 < errors[1] / errors[2] < 2.4
    assert stretching_error(32, stretch=False) > 20 * errors[1]
