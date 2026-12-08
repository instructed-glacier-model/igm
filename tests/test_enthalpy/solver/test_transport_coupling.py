"""Manufactured solutions and regressions for the thermal transport policy."""

import numpy as np
import pytest
import tensorflow as tf

from igm.common.runner.modules.src import check_module_needs
from igm.processes import enthalpy
from igm.processes.enthalpy.geometry import (
    initialize_enthalpy_geometry,
    update_enthalpy_geometry,
)
from igm.processes.enthalpy.solver.horizontal.horizontal import update_horizontal
from igm.processes.thk import thk
from igm.processes.thk.masks import WATER_LEVEL_NO_OCEAN, iceflow_node_mask

from .helpers import column_state, config, record_transport_inputs
from .test_thermal_velocity import BASES, profile

SCHEMES = ["explicit", "implicit", "implicit_x", "adi", "ffsl"]


def coupled(
    scheme="explicit", basis="lagrange", nz_u=4, boundary="symmetric", front="none"
):
    if scheme == "adi":
        boundary = "zero"
    cfg = config(basis, nz_u, nz_e=11)
    cfg.processes.thk.scheme = scheme
    cfg.processes.thk.front.method = front
    cfg.processes.thk.slope_type = "superbee"
    cfg.processes.thk.boundary = {
        s: boundary for s in ("left", "right", "top", "bottom")
    }
    state = column_state(
        cfg, np.linspace(-5.0, -25.0, 11), shape=(6, 32), dx=100.0, dt=0.1
    )
    state.water_level = tf.constant(WATER_LEVEL_NO_OCEAN)
    state.it = 0
    state.ubar = tf.zeros_like(state.thk)
    state.vbar = tf.zeros_like(state.thk)
    state.smb = tf.fill(state.thk.shape, 0.7)
    state.bmb = tf.fill(state.thk.shape, -0.2)
    thk.initialize(cfg, state)
    initialize_enthalpy_geometry(cfg, state)
    record_transport_inputs(state)
    return cfg, state


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("basis,nz_u", BASES)
def test_plug_flow_and_geometry_sources_through_every_backend(scheme, basis, nz_u):
    cfg, state = coupled(scheme, basis, nz_u)
    # A constant physical velocity needs the proper DOFs for modal bases.
    state.U = tf.broadcast_to(profile(cfg, 80.0, 80.0), state.U.shape)
    state.ubar = tf.einsum("j,jkl->kl", state.iceflow.discr_v.V_bar, state.U)
    state.thk *= tf.constant(1.0 + 0.1 * np.sin(np.arange(32)), tf.float32)[None]
    thk.update(cfg, state)
    # Keep margin exclusions inactive to exercise the transport calculation.
    w, margin, _, _ = update_enthalpy_geometry(cfg, state)
    assert not margin.numpy().any()
    w = w.numpy()
    z = state.iceflow.discr_v.enthalpy.zeta.numpy()
    np.testing.assert_allclose(
        w, np.broadcast_to(-0.2 - 0.5 * z[:, None, None], w.shape), atol=2e-4
    )
    assert not hasattr(state, "dthkdt")


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("basis,nz_u", BASES)
def test_independently_integrated_sheared_flow(scheme, basis, nz_u):
    cfg, state = coupled(scheme, basis, nz_u)
    # u(x,ζ) = (1 + a x) q(ζ), H constant: div G = H a (Iζ - ζ I1).
    a = 1e-4
    dofs = profile(cfg, 20.0, 90.0)[:, 0, 0]
    state.U = tf.constant(
        dofs[:, None, None]
        * np.ones((1, 6, 1))
        * (1.0 + a * np.arange(32)[None, None, :] * 100.0),
        tf.float32,
    )
    discr = state.iceflow.discr_v
    # Numerical quadrature of basis functions, independent of the new integral maps.
    fine = np.linspace(0.0, 1.0, 100001, dtype=np.float32)
    q = dofs @ np.stack([f(tf.constant(fine)).numpy() for f in discr.basis_fct])
    integral = np.r_[
        0.0, np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(fine), dtype=np.float64)
    ]
    z = discr.enthalpy.zeta.numpy()
    Iz = np.interp(z, fine, integral)
    expected = -1000.0 * a * (Iz - z * integral[-1]) - 0.5 * z - 0.2
    record_transport_inputs(state)
    # Keep margin exclusions inactive to exercise the transport calculation.
    w, margin, _, _ = update_enthalpy_geometry(cfg, state)
    assert not margin.numpy().any()
    w = w.numpy()[:, 2:-2, 4:-4]
    np.testing.assert_allclose(
        w, np.broadcast_to(expected[:, None, None], w.shape), atol=3e-4
    )


@pytest.mark.parametrize("melt", [-0.3, 0.0, 0.3])
@pytest.mark.parametrize("correct", [False, True])
@pytest.mark.parametrize("active_bmb", [False, True])
def test_melt_refreezing_and_inactive_restart_bmb(melt, correct, active_bmb):
    cfg, state = coupled()
    if not active_bmb:
        state.thk_components.basal_mass_balance = False
    cfg.processes.enthalpy.solver.correct_w_for_melt = correct
    initialize_enthalpy_geometry(cfg, state)
    state.bmb = tf.fill(state.thk.shape, -melt)
    state.basal_melt_rate = tf.fill(state.thk.shape, 0.1)
    z = state.iceflow.discr_v.enthalpy.zeta.numpy()
    if active_bmb:
        source = 0.7 - melt
        melt_advection = melt
    else:
        source = 0.7
        melt_advection = 0.1
    if not correct:
        melt_advection = 0.0
    expected = -source * z - melt_advection
    record_transport_inputs(state)
    w, _, _, _ = update_enthalpy_geometry(cfg, state)
    w = w.numpy()
    np.testing.assert_allclose(
        w, np.broadcast_to(expected[:, None, None], w.shape), atol=1e-6
    )


def test_stale_rate_is_ignored_and_adaptive_dt_does_not_reconstruct_geometry():
    cfg, state = coupled("implicit")
    state.U = tf.ones_like(state.U) * 80.0
    thk.update(cfg, state)
    initial, _, _, _ = update_enthalpy_geometry(cfg, state)
    initial = initial.numpy()
    state.dthkdt = tf.fill(state.thk.shape, -1e8)  # old restart field
    state.dt = tf.constant(0.017)
    record_transport_inputs(state)
    w, _, _, _ = update_enthalpy_geometry(cfg, state)
    np.testing.assert_array_equal(w, initial)


@pytest.mark.parametrize(
    "boundary,scheme",
    [
        ("symmetric", "explicit"),
        ("periodic", "implicit"),
        ("zero", "explicit"),
        ("dirichlet", "explicit"),
    ],
)
def test_constant_specific_enthalpy_is_preserved(boundary, scheme):
    cfg, state = coupled(scheme, boundary=boundary)
    state.E = tf.ones_like(state.E) * -50000.0
    initialize_enthalpy_geometry(cfg, state)
    state.U = tf.ones_like(state.U) * tf.linspace(-80.0, 100.0, 32)[None, None]
    state.V = tf.ones_like(state.V) * 20.0
    before = state.E.numpy()
    record_transport_inputs(state)
    _, margin, x_mask, y_mask = update_enthalpy_geometry(cfg, state)
    update_horizontal(cfg, state, margin, x_mask, y_mask)
    np.testing.assert_array_equal(state.E, before)


def test_dirichlet_inflow_remembers_initial_boundary_profile():
    cfg, state = coupled(boundary="dirichlet")
    initial = state.E.numpy()
    initialize_enthalpy_geometry(cfg, state)
    state.E = state.E + 1000.0
    state.U = tf.ones_like(state.U) * 100.0
    before = state.E.numpy()
    record_transport_inputs(state)
    _, margin, x_mask, y_mask = update_enthalpy_geometry(cfg, state)
    update_horizontal(cfg, state, margin, x_mask, y_mask)
    # Positive flow enters at left with the initial profile, C = dt u/dx = .1.
    np.testing.assert_allclose(
        state.E.numpy()[..., 0],
        before[..., 0] - 0.1 * (before[..., 0] - initial[..., 0]),
        atol=0.005,
    )
    np.testing.assert_array_equal(state.E.numpy()[..., 1:], before[..., 1:])


@pytest.mark.parametrize("scheme", ["explicit", "implicit", "implicit_x", "adi"])
def test_active_domain_blocks_heat_and_masks_geometry_sources(scheme):
    cfg, state = coupled(scheme)
    state.thk_active_mask = tf.constant(
        np.broadcast_to(np.arange(32)[None] < 16, (6, 32))
    )
    state.U = tf.ones_like(state.U) * 100.0
    state.E = tf.where(state.thk_active_mask[None], -50000.0, -70000.0) + tf.zeros_like(
        state.E
    )
    before = state.E.numpy()
    record_transport_inputs(state)
    # Keep margin exclusions inactive to exercise the transport calculation.
    _, margin, x_mask, y_mask = update_enthalpy_geometry(cfg, state)
    assert not margin.numpy().any()
    update_horizontal(cfg, state, margin, x_mask, y_mask)
    np.testing.assert_array_equal(state.E, before)
    record_transport_inputs(state)
    # Keep margin exclusions inactive to exercise the transport calculation.
    w, margin, _, _ = update_enthalpy_geometry(cfg, state)
    assert not margin.numpy().any()
    w = w.numpy()
    np.testing.assert_allclose(w[:, :, 16:], -0.2, atol=1e-6)
    np.testing.assert_allclose(w[-1, :, :16], -0.7, atol=1e-6)


@pytest.mark.parametrize("front", ["sub_grid", "level_set"])
@pytest.mark.parametrize("dt", [0.1, 1.2])
def test_margin_treatment_avoids_spurious_front_advection(front, dt):
    cfg, state = coupled(front=front)
    # Reinitialize as a floating shelf with zero off-ice velocity.
    state.thk = tf.constant(
        np.broadcast_to(np.r_[np.full(15, 500.0), np.zeros(17)], (6, 32)), tf.float32
    )
    state.topg = tf.ones_like(state.thk) * -5000.0
    state.water_level = tf.constant(0.0)
    state.smb = state.bmb = tf.zeros_like(state.thk)
    thk.initialize(cfg, state)
    initialize_enthalpy_geometry(cfg, state)
    known = iceflow_node_mask(
        state.thk, state.usurf, state.water_level, state.thk_components.rho_ratio
    )
    state.U = tf.constant(profile(cfg, 20.0, 100.0)) * tf.cast(known[None], tf.float32)
    state.ubar = tf.einsum("j,jkl->kl", state.iceflow.discr_v.V_bar, state.U)
    state.dt = tf.constant(dt)
    thk.update(cfg, state)
    w, margin, x_mask, y_mask = update_enthalpy_geometry(cfg, state)
    w = w.numpy()
    last_full = np.flatnonzero(state.thk.numpy()[3] > 0.0)[-1]
    assert margin.numpy()[3, last_full]
    np.testing.assert_allclose(w[:, 2:4, last_full - 3 : last_full + 1], 0.0, atol=5e-5)
    state.E = tf.ones_like(state.E) * -50000.0
    update_horizontal(cfg, state, margin, x_mask, y_mask)
    np.testing.assert_array_equal(state.E, -50000.0)


def test_real_dependency_checker_accepts_enthalpy_without_physical_W():
    _, state = coupled()
    state.arrhenius = tf.ones_like(state.thk)
    assert not hasattr(state, "W")
    check_module_needs([enthalpy], state)


def test_boundaries_are_cached_from_resolved_transport():
    cfg, state = coupled("implicit")
    options = state.enthalpy_geometry.options
    cfg.processes.thk.boundary.left = "zero"  # Resolved boundary remains symmetric.
    record_transport_inputs(state)
    _, margin, x_mask, y_mask = update_enthalpy_geometry(cfg, state)
    update_horizontal(cfg, state, margin, x_mask, y_mask)
    assert state.enthalpy_geometry.options is options
    assert options["boundaries"].left == "symmetric"


@pytest.mark.parametrize("boundary", ["zero", "symmetric", "periodic", "dirichlet"])
def test_sheared_flow_boundary_fluxes_against_hand_computed_upwind_faces(boundary):
    scheme = "implicit" if boundary == "periodic" else "explicit"
    cfg, state = coupled(scheme, boundary=boundary)
    # Compare the fixed thermal scheme with an independent face-flux calculation.
    state.U = tf.broadcast_to(profile(cfg, 20.0, 100.0), state.U.shape)
    fine = np.linspace(0.0, 1.0, 20001, dtype=np.float32)
    dofs = state.U.numpy()[:, 0, 0]
    q = dofs @ np.stack(
        [f(tf.constant(fine)).numpy() for f in state.iceflow.discr_v.basis_fct]
    )
    I = np.r_[0.0, np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(fine), dtype=np.float64)]
    z = state.iceflow.discr_v.enthalpy.zeta.numpy()
    shear = np.interp(z, fine, I) - z * I[-1]
    # u>0: open inflow carries zero H, open outflow carries the edge H;
    # symmetry has zero normal face speed; periodic/Dirichlet carry H both sides.
    flux = np.ones(33) * 1000.0
    if boundary == "zero":
        flux[0] = 0.0
    elif boundary == "symmetric":
        flux[0] = flux[-1] = 0.0
    div = np.diff(flux) / 100.0
    expected = -shear[:, None, None] * div[None, None] - 0.5 * z[:, None, None] - 0.2
    record_transport_inputs(state)
    # Keep margin exclusions inactive to exercise the transport calculation.
    w, margin, _, _ = update_enthalpy_geometry(cfg, state)
    assert not margin.numpy().any()
    w = w.numpy()
    np.testing.assert_allclose(w, np.broadcast_to(expected, w.shape), atol=2e-4)


def advection_error(nx, steps, semidiscrete=False):
    cfg = config(nz_e=5)
    cfg.processes.thk.boundary = {
        s: "periodic" for s in ("left", "right", "top", "bottom")
    }
    cfg.processes.thk.scheme = "implicit"
    L, speed, T = 3200.0, 100.0, 8.0
    dx = L / nx
    x = np.arange(nx) * dx
    state = column_state(
        cfg, np.full(5, -10.0), U=speed, shape=(3, nx), dx=dx, dt=T / steps
    )
    state.E = tf.constant(
        np.broadcast_to(-50000.0 + 1000.0 * np.sin(2.0 * np.pi * x / L), state.E.shape),
        tf.float32,
    )
    for _ in range(steps):
        record_transport_inputs(state)
        _, margin, x_mask, y_mask = update_enthalpy_geometry(cfg, state)
        update_horizontal(cfg, state, margin, x_mask, y_mask)
    if semidiscrete:
        lam = -speed / dx * (1.0 - np.exp(-2j * np.pi / nx))
        wave = np.imag(np.exp(lam * T) * np.exp(2j * np.pi * x / L))
    else:
        wave = np.sin(2.0 * np.pi * (x - speed * T) / L)
    exact = -50000.0 + 1000.0 * wave
    return np.sqrt(np.mean((state.E.numpy()[2, 1] - exact) ** 2))


def test_periodic_horizontal_advection_converges_in_space():
    errors = [advection_error(nx, nx) for nx in (24, 48, 96)]
    assert 1.7 < errors[0] / errors[1] < 2.3
    assert 1.7 < errors[1] / errors[2] < 2.3


def test_horizontal_advection_converges_in_time_against_semidiscrete_solution():
    errors = [advection_error(32, n, semidiscrete=True) for n in (16, 32, 64)]
    assert 1.8 < errors[0] / errors[1] < 2.2
    assert 1.8 < errors[1] / errors[2] < 2.2


def test_fixed_shapes_and_policy_do_not_retrace_when_velocity_and_dt_change():
    from igm.processes.enthalpy.geometry import _update_enthalpy_geometry

    cfg, state = coupled()
    record_transport_inputs(state)
    update_enthalpy_geometry(cfg, state)
    count = _update_enthalpy_geometry.experimental_get_tracing_count()
    for speed, dt in [(30.0, 0.17), (70.0, 0.03)]:
        state.U = tf.ones_like(state.U) * speed
        state.dt = tf.constant(dt)
        record_transport_inputs(state)
        update_enthalpy_geometry(cfg, state)
    assert _update_enthalpy_geometry.experimental_get_tracing_count() == count


def test_evolving_geometry_requires_thickness_to_initialize_first():
    from igm.common import State

    cfg = config()
    with pytest.raises(ValueError, match="Place 'thk' before 'enthalpy'"):
        enthalpy.initialize(cfg, State())


@pytest.mark.parametrize("scheme", SCHEMES)
def test_adaptive_dt_and_stale_rate_do_not_change_interior_sheared_flow(scheme):
    cfg, state = coupled(scheme)
    x = np.linspace(0.0, 1.0, 32, dtype=np.float32)
    state.U = tf.broadcast_to(
        profile(cfg, 20.0 + 10.0 * x, 90.0 + 100.0 * x), state.U.shape
    )
    state.ubar = tf.einsum("j,jkl->kl", state.iceflow.discr_v.V_bar, state.U)
    thk.update(cfg, state)
    before, margin, _, _ = update_enthalpy_geometry(cfg, state)
    assert not margin.numpy().any()
    before = before.numpy()
    state.dthkdt = tf.fill(state.thk.shape, -1e8)
    state.dt *= 0.17
    after, _, _, _ = update_enthalpy_geometry(cfg, state)
    after = after.numpy()
    np.testing.assert_allclose(after[:, 2:-2, 5:-5], before[:, 2:-2, 5:-5], atol=1e-4)


@pytest.mark.parametrize("basis,nz_u", BASES)
@pytest.mark.parametrize("speed", [-80.0, 80.0])
def test_smoothed_thickness_transport_preserves_thermal_plug_flow(basis, nz_u, speed):
    cfg, state = coupled(basis=basis, nz_u=nz_u)
    cfg.processes.thk.divflux_smooth_sigma = 0.8
    state.U = tf.broadcast_to(profile(cfg, speed, speed), state.U.shape)
    state.ubar = tf.einsum("j,jkl->kl", state.iceflow.discr_v.V_bar, state.U)
    state.thk *= tf.constant(1.0 + 0.1 * np.sin(np.arange(32)), tf.float32)[None]
    thk.initialize(cfg, state)
    thk.update(cfg, state)
    w, margin, _, _ = update_enthalpy_geometry(cfg, state)
    assert not margin.numpy().any()
    w = w.numpy()
    z = state.iceflow.discr_v.enthalpy.zeta.numpy()
    # Allow float32 roundoff from O(1e5) layer fluxes and cancellation;
    # errors from reduced-precision maps are much larger.
    np.testing.assert_allclose(
        w, np.broadcast_to(-0.2 - 0.5 * z[:, None, None], w.shape), atol=5e-4
    )


@pytest.mark.parametrize("axis", ["x", "y"])
def test_periodic_active_domain_blocks_wrapped_mass_and_heat_flux(axis):
    cfg, state = coupled("implicit", boundary="periodic")
    cfg.processes.thk.domain.constraints = [
        {"method": "state_mask", "field": "restricted"}
    ]
    if axis == "x":
        active = np.broadcast_to(np.arange(32)[None] < 16, (6, 32))
        state.U = tf.ones_like(state.U) * 80.0
        state.ubar = tf.ones_like(state.thk) * 80.0
    else:
        active = np.broadcast_to(np.arange(6)[:, None] < 3, (6, 32))
        state.V = tf.ones_like(state.V) * 80.0
        state.vbar = tf.ones_like(state.thk) * 80.0
    state.restricted = tf.constant(active)
    state.smb = state.bmb = tf.zeros_like(state.thk)
    state.E = tf.where(state.restricted[None], -50000.0, -70000.0) + tf.zeros_like(
        state.E
    )
    thk.initialize(cfg, state)
    initialize_enthalpy_geometry(cfg, state)
    initial_mass = float(tf.reduce_sum(state.thk))
    initial_E = state.E.numpy().copy()
    thk.update(cfg, state)
    _, margin, x_mask, y_mask = update_enthalpy_geometry(cfg, state)
    assert not margin.numpy().any()
    np.testing.assert_allclose(
        float(tf.reduce_sum(state.thk)), initial_mass, rtol=0.0, atol=0.05
    )
    update_horizontal(cfg, state, margin, x_mask, y_mask)
    np.testing.assert_array_equal(state.E, initial_E)
