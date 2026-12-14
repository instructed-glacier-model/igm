#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Tests of bedrock_temperature: the bedrock column alone, then coupled to the
enthalpy module for ice at rest."""

import os

import numpy as np
import pytest
import tensorflow as tf
from scipy.special import erfc

import igm
from igm.common import State
from igm.common.runner.configuration.loader import load_yaml_recursive
from igm.processes import bedrock_temperature, enthalpy
from igm.processes.bedrock_temperature.solver.utils import (
    compute_end_temperature,
    heat_content,
    solve_column,
)
from igm.processes.bedrock_temperature.top.utils import compute_top_tf

pytestmark = [pytest.mark.fast, pytest.mark.unit]

SPY = 31556926.0
K, RHO_C = 3.0, 3.3e6
NY, NX = 2, 3


# --- Bedrock column alone, with a prescribed top temperature ---


def _grid(n=41, depth=1000.0, power=2.0):
    z = -depth * np.linspace(1.0, 0.0, n) ** power
    return z, tf.constant(np.diff(z)[:, None, None], tf.float32)


def _step(T, flux, T_top, dz, dt):
    dT0, T1, flux_ref, conductance = solve_column(T, flux, T_top, dz, dt, K, RHO_C)
    return compute_end_temperature(T, dT0, T1, T_top), flux_ref, conductance


def test_step_of_the_top_temperature_diffuses_as_erfc():
    # Semi-infinite solid at 0, top set to dT at t = 0:
    # T = dT erfc(d / (2 sqrt(kappa t)))
    n, depth = 201, 2000.0
    z, dz = _grid(n=n, depth=depth, power=2.0)
    dT, dt, steps = 5.0, 2.0 * SPY, 500  # 1000 years: diffusion length ~ 170 m
    T = tf.zeros((n, 1, 1))
    zero = tf.zeros((1, 1))
    for _ in range(steps):
        T, flux_top, _ = _step(T, zero, tf.fill((1, 1), dT), dz, dt)

    kappa = K / RHO_C
    t = steps * dt
    exact = dT * erfc(-z / (2.0 * np.sqrt(kappa * t)))
    np.testing.assert_allclose(T.numpy().ravel(), exact, atol=0.01)
    # Flux into the bedrock: k dT / sqrt(pi kappa t)
    np.testing.assert_allclose(
        -flux_top.numpy().item(), K * dT / np.sqrt(np.pi * kappa * t), rtol=0.01
    )


def test_heat_content_changes_by_the_net_flux():
    z, dz = _grid()
    flux = tf.fill((1, 1), 0.065)
    T = tf.zeros((41, 1, 1))
    dt = 20.0 * SPY
    received = 0.0
    for i in range(50):
        T_top = tf.fill((1, 1), -8.0 if i < 25 else -2.0)
        T, flux_top, _ = _step(T, flux, T_top, dz, dt)
        received += (0.065 - flux_top.numpy().item()) * dt
    stored = heat_content(T, dz, RHO_C).numpy().item()
    np.testing.assert_allclose(stored, received, rtol=1e-5)


# --- Bedrock coupled to the enthalpy module ---


def config():
    """The default configuration, with a fixed geometry and no basal mass balance."""
    cfg = load_yaml_recursive(
        os.path.join(igm.__path__[0], "conf"), exclude=["assimilations/pretraining"]
    )
    del cfg.processes.thk
    del cfg.processes.bmb
    return cfg


def setup(dt, thk=400.0, air_temp=-20.0, flux=0.065, topg=0.0, inputs=None):
    """Ice at rest on a dry bed, uniform unless thk/topg are (NY, NX) arrays.

    inputs: further fields set before the modules are initialized.
    """
    cfg = config()
    nz_u = cfg.processes.iceflow.numerics.Nz
    thk = np.broadcast_to(np.float32(thk), (NY, NX))
    topg = np.broadcast_to(np.float32(topg), (NY, NX))

    state = State()
    state.x = tf.constant(np.arange(NX, dtype=np.float32) * 1000.0)
    state.y = tf.constant(np.arange(NY, dtype=np.float32) * 1000.0)
    state.dx = tf.Variable(1000.0, trainable=False)
    state.dX = tf.Variable(tf.fill((NY, NX), 1000.0), trainable=False)
    state.thk = tf.Variable(thk)
    state.topg = tf.Variable(topg)
    state.lsurf = tf.constant(topg)
    state.usurf = tf.Variable(topg + thk)
    state.it = 0
    state.t = tf.Variable(0.0, trainable=False)
    state.dt = tf.Variable(dt, trainable=False)
    state.air_temp = tf.fill((1, NY, NX), air_temp)
    state.basal_heat_flux = tf.fill((NY, NX), flux)
    state.h_water_till = tf.zeros((NY, NX))
    state.tau_ref = tf.zeros((NY, NX))
    state.U = tf.zeros((nz_u, NY, NX))
    state.V = tf.zeros((nz_u, NY, NX))
    state.W = tf.zeros((nz_u, NY, NX))
    for name, value in (inputs or {}).items():
        setattr(state, name, value)

    bedrock_temperature.initialize(cfg, state)
    enthalpy.initialize(cfg, state)
    return cfg, state


def step(cfg, state, n=1):
    for _ in range(n):
        bedrock_temperature.update(cfg, state)
        enthalpy.update(cfg, state)


def temperatures(cfg, state):
    """Bedrock and ice temperatures (K) at the end of the last step, bottom first."""
    thermal = cfg.processes.enthalpy.thermal
    bedrock_temperature.compute_diagnostics(cfg, state)
    return state.T_bedrock.numpy(), state.E.numpy() / thermal.c_ice + thermal.T_ref


def _set_steady_ice(cfg, state, T_s, flux):
    """Ice in steady conduction of `flux` below a surface at T_s (K)."""
    thermal = cfg.processes.enthalpy.thermal
    zeta = state.iceflow.discr_v.enthalpy.zeta.numpy()[:, None, None]
    T = T_s + flux * state.thk.numpy()[None] * (1.0 - zeta) / thermal.k_ice
    state.E = tf.constant(thermal.c_ice * (T - thermal.T_ref), tf.float32)


def test_steady_state_is_kept():
    cfg, state = setup(dt=50.0, thk=200.0, air_temp=-10.0)
    _set_steady_ice(cfg, state, 263.15, 0.065)
    step(cfg, state, 20)
    T_bed, T_ice = temperatures(cfg, state)
    np.testing.assert_allclose(T_ice[0], 263.15 + 0.065 * 200.0 / 2.1, atol=5e-3)
    np.testing.assert_allclose(state.bedrock_heat_flux.numpy(), 0.065, rtol=5e-3)


def _monolithic(cfg, state, T_bed, T_ice, T_s, flux, dt, steps):
    """Ice and bedrock solved as one system (float64), with the discretisation
    of both modules: the reference of the implicit coupling."""
    thermal_i = cfg.processes.enthalpy.thermal
    thermal_b = cfg.processes.bedrock_temperature.thermal
    rho_i = cfg.processes.iceflow.physics.ice_density

    dzb = np.diff(state.bedrock_temperature.z.numpy().astype(np.float64))
    w = np.concatenate([[dzb[0] / 2], (dzb[:-1] + dzb[1:]) / 2, [dzb[-1] / 2]])
    C = thermal_b.bedrock_density * thermal_b.c_bedrock * w / dt
    g = thermal_b.k_bedrock / dzb
    dzi = state.iceflow.discr_v.enthalpy.dzeta.numpy().ravel().astype(np.float64)
    dzi = dzi * float(state.thk[0, 0])
    kappa = thermal_i.k_ice / (rho_i * thermal_i.c_ice)

    nb, ni = len(w), len(dzi) + 1
    n = nb + ni - 1  # the top of the bedrock is the base of the ice
    x = np.concatenate([T_bed, T_ice[1:]]).astype(np.float64)
    for _ in range(steps):
        A, b = np.zeros((n, n)), np.zeros(n)
        for i in range(nb):
            A[i, i] += C[i]
            b[i] += C[i] * x[i]
            if i > 0:
                A[i, i] += g[i - 1]
                A[i, i - 1] -= g[i - 1]
            if i < nb - 1:
                A[i, i] += g[i]
                A[i, i + 1] -= g[i]
        b[0] += flux
        # flux into the ice at its base: -k_ice (T_1 - T_0) / dz_0
        i = nb - 1
        A[i, i] += thermal_i.k_ice / dzi[0]
        A[i, i + 1] -= thermal_i.k_ice / dzi[0]
        for j in range(1, ni - 1):
            i = nb - 1 + j
            cw = (dzi[j - 1] + dzi[j]) / 2
            lo, up = dt * kappa / (cw * dzi[j - 1]), dt * kappa / (cw * dzi[j])
            A[i, i - 1], A[i, i], A[i, i + 1] = -lo, 1 + lo + up, -up
            b[i] = x[i]
        A[-1, -1], b[-1] = 1.0, T_s
        x = np.linalg.solve(A, b)
    return x[:nb], x[nb - 1 :]


def test_implicit_coupling_is_the_monolithic_solve():
    # Ice at -10 C below a surface at -20 C: the base warms, then cools
    dt, steps = 20.0, 60
    cfg, state = setup(dt=dt)
    thermal = cfg.processes.enthalpy.thermal
    state.E = thermal.c_ice * (263.15 - thermal.T_ref) * tf.ones_like(state.E)
    step(cfg, state)
    T_bed0, T_ice0 = temperatures(cfg, state)

    step(cfg, state, steps)
    T_bed, T_ice = temperatures(cfg, state)

    ref_bed, ref_ice = _monolithic(
        cfg, state, T_bed0[:, 0, 0], T_ice0[:, 0, 0], 253.15, 0.065, dt * SPY, steps
    )
    assert np.abs(T_ice[0, 0, 0] - T_ice0[0, 0, 0]) > 1.0  # the base did evolve
    np.testing.assert_allclose(T_bed[:, 0, 0], ref_bed, atol=5e-3)
    np.testing.assert_allclose(T_ice[:, 0, 0], ref_ice, atol=5e-3)


def test_follows_the_vertical_update_of_the_enthalpy():
    # Four steps of 5 years with a vertical update every 20 years: one step of 20 years
    cfg, state = setup(dt=5.0)
    cfg.processes.enthalpy.solver.vertical_update_freq = 20.0
    thermal = cfg.processes.enthalpy.thermal
    state.E = thermal.c_ice * (263.15 - thermal.T_ref) * tf.ones_like(state.E)
    for it in range(1, 5):
        state.it = it
        state.t.assign(5.0 * it)
        step(cfg, state)
    T_bed, T_ice = temperatures(cfg, state)

    cfg_long, long = setup(dt=20.0)
    long.E = thermal.c_ice * (263.15 - thermal.T_ref) * tf.ones_like(long.E)
    long.it = 1
    long.t.assign(20.0)
    step(cfg_long, long)
    T_bed_long, T_ice_long = temperatures(cfg_long, long)

    assert np.abs(T_ice[0] - 263.15).max() > 0.1  # the base did evolve
    np.testing.assert_array_equal(T_bed, T_bed_long)
    np.testing.assert_array_equal(T_ice, T_ice_long)


def test_must_be_listed_before_enthalpy():
    cfg, state = setup(dt=1.0)
    with pytest.raises(ValueError, match="before 'enthalpy'"):
        bedrock_temperature.initialize(cfg, state)


def test_heat_flux_is_saved_before_the_first_step():
    # Output at the start: no step yet with the time module listed first (dt = 0),
    # nor with a vertical update every 20 years
    for dt, freq in [(0.0, 0.0), (5.0, 20.0)]:
        cfg, state = setup(dt=dt)
        cfg.processes.enthalpy.solver.vertical_update_freq = freq
        state.t.assign(dt)
        step(cfg, state)
        bedrock_temperature.compute_diagnostics(
            cfg, state, {"T_bedrock", "bedrock_heat_flux"}
        )
        np.testing.assert_allclose(state.bedrock_heat_flux.numpy(), 0.065, rtol=1e-4)


def test_restart_continues_the_run():
    cfg, state = setup(dt=20.0)
    thermal = cfg.processes.enthalpy.thermal
    state.E = thermal.c_ice * (263.15 - thermal.T_ref) * tf.ones_like(state.E)
    step(cfg, state, 10)
    bedrock_temperature.compute_diagnostics(cfg, state)
    saved = dict(
        T_bedrock=state.T_bedrock,
        geothermal_heat_flux=state.geothermal_heat_flux,
        basal_heat_flux=state.basal_heat_flux,
    )
    E = state.E
    step(cfg, state, 10)
    T_bed, T_ice = temperatures(cfg, state)

    cfg_r, restart = setup(dt=20.0, inputs=saved)
    restart.E = E
    step(cfg_r, restart, 10)
    T_bed_r, T_ice_r = temperatures(cfg_r, restart)

    # Equal up to the rounding of T_bedrock, saved in K
    np.testing.assert_allclose(T_bed_r, T_bed, atol=1e-4)
    np.testing.assert_allclose(T_ice_r, T_ice, atol=1e-4)


def test_restart_keeps_the_ice_base_with_the_time_module_first():
    # The first update of the restart has dt = 0: the ice base keeps the saved flux
    cfg, state = setup(dt=20.0)
    thermal = cfg.processes.enthalpy.thermal
    state.E = thermal.c_ice * (263.15 - thermal.T_ref) * tf.ones_like(state.E)
    step(cfg, state, 10)
    bedrock_temperature.compute_diagnostics(cfg, state)
    saved = dict(
        T_bedrock=state.T_bedrock,
        geothermal_heat_flux=state.geothermal_heat_flux,
        bedrock_heat_flux=state.bedrock_heat_flux,
    )

    cfg_r, restart = setup(dt=0.0, inputs=saved)
    restart.E = state.E
    step(cfg_r, restart)
    bedrock_temperature.compute_diagnostics(cfg_r, restart)

    np.testing.assert_allclose(restart.E, state.E, rtol=1e-6)
    np.testing.assert_allclose(
        restart.bedrock_heat_flux, state.bedrock_heat_flux, rtol=1e-6
    )


def test_restart_needs_the_geothermal_flux_and_the_same_levels():
    nz = config().processes.bedrock_temperature.numerics.Nz
    T_bedrock = tf.fill((nz, NY, NX), 270.0)
    with pytest.raises(ValueError, match="without geothermal_heat_flux"):
        setup(dt=1.0, inputs=dict(T_bedrock=T_bedrock))
    with pytest.raises(ValueError, match="levels"):
        setup(
            dt=1.0,
            inputs=dict(
                T_bedrock=T_bedrock[1:], geothermal_heat_flux=tf.fill((NY, NX), 0.065)
            ),
        )


def test_vertical_spacing_below_one_is_refused():
    cfg = config()
    cfg.processes.bedrock_temperature.numerics.vert_spacing = 0.5
    state = State()
    state.thk = tf.zeros((NY, NX))
    with pytest.raises(ValueError, match="vert_spacing"):
        bedrock_temperature.initialize(cfg, state)


def test_ice_free_columns_keep_the_geothermal_flux():
    # Ice-free land (top at the mean air temperature) and ice-free ocean (top at the
    # pressure-melting point of the water column), next to grounded ice
    thk = np.full((NY, NX), 400.0, np.float32)
    topg = np.zeros((NY, NX), np.float32)
    thk[0, 0], topg[0, 0] = 0.0, 100.0
    thk[0, 1], topg[0, 1] = 0.0, -500.0
    cfg, state = setup(
        dt=50.0, thk=thk, topg=topg, inputs=dict(water_level=tf.zeros((NY, NX)))
    )
    step(cfg, state, 20)
    T_bed, _ = temperatures(cfg, state)

    thermal = cfg.processes.enthalpy.thermal
    physics = cfg.processes.iceflow.physics
    T_seafloor = (
        thermal.T_pmp_ref
        - thermal.beta * physics.water_density * physics.gravity_cst * 500.0
    )
    np.testing.assert_allclose(T_bed[-1, 0, 0], 253.15, atol=1e-3)
    np.testing.assert_allclose(T_bed[-1, 0, 1], T_seafloor, atol=1e-3)
    np.testing.assert_allclose(state.bedrock_heat_flux.numpy()[0, :2], 0.065, rtol=1e-3)


def test_time_step_changes_do_not_retrace():
    cfg, state = setup(dt=1.0)
    step(cfg, state)
    compiled = [solve_column, compute_top_tf]
    traces = [fn.experimental_get_tracing_count() for fn in compiled]
    for dt in [2.0, 0.5, 3.0]:
        state.dt.assign(dt)
        step(cfg, state)
    assert [fn.experimental_get_tracing_count() for fn in compiled] == traces
