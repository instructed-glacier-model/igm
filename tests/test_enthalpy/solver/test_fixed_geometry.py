"""Fixed thermal grids retain the mean divergence instead of cancelling it."""

import numpy as np
import pytest
import tensorflow as tf

from igm.processes.enthalpy import enthalpy
from igm.processes.enthalpy.geometry import update_enthalpy_geometry

from .helpers import column_state, config
from .test_thermal_velocity import BASES, profile


@pytest.mark.parametrize("basis,nz_u", BASES)
@pytest.mark.parametrize("direction", ["x", "-x", "y", "-y"])
@pytest.mark.parametrize("melt", [0.0, 0.2])
def test_fixed_geometry_uniform_flow_has_no_boundary_divergence(
    basis, nz_u, direction, melt
):
    cfg = config(basis, nz_u, nz_e=7)
    del cfg.processes.thk
    del cfg.processes.bmb
    speed = 100.0
    if direction.startswith("-"):
        speed = -speed
    dofs = profile(cfg, speed, speed)
    U = 0.0
    V = 0.0
    if direction.endswith("x"):
        U = dofs
    else:
        V = dofs
    state = column_state(cfg, np.full(7, -10.0), U=U, V=V, shape=(5, 7), dx=1000.0)
    state.basal_melt_rate = tf.fill(state.thk.shape, melt)

    w, margin, _, _ = update_enthalpy_geometry(cfg, state)

    assert not margin.numpy().any()
    # Uniform incompressible flow has W=-M, including every boundary column.
    np.testing.assert_allclose(w, -melt, atol=1e-5)


def test_fixed_geometry_boundary_uses_current_thickness():
    cfg = config(nz_e=7)
    del cfg.processes.thk
    state = column_state(cfg, np.full(7, -10.0), U=100.0, shape=(5, 7), dx=1000.0)
    state.thk = tf.fill(state.thk.shape, 1500.0)

    w, _, _, _ = update_enthalpy_geometry(cfg, state)

    np.testing.assert_array_equal(w, 0.0)


@pytest.mark.parametrize("basis,nz_u", BASES)
@pytest.mark.parametrize("shear", [False, True])
def test_fixed_geometry_against_independent_velocity_integral(basis, nz_u, shear):
    cfg = config(basis, nz_u, nz_e=11)
    del cfg.processes.thk
    cfg.processes.enthalpy.solver.correct_w_for_melt = True
    state = column_state(cfg, np.full(11, -10.0), shape=(6, 32), dx=100.0)
    a = 1e-4
    dofs = profile(cfg, 20.0, 90.0 if shear else 20.0)[:, 0, 0]
    x = np.arange(32) * 100.0
    state.U = tf.constant(
        dofs[:, None, None] * np.ones((1, 6, 1)) * (1.0 + a * x[None, None]), tf.float32
    )
    state.smb = tf.fill(state.thk.shape, 1000.0)  # No geometry source is applied.
    state.bmb = tf.fill(state.thk.shape, -0.2)
    state.dthkdt = tf.fill(state.thk.shape, 1e8)  # Stale restart data is ignored.
    fine = np.linspace(0.0, 1.0, 100001, dtype=np.float32)
    q = dofs @ np.stack(
        [f(tf.constant(fine)).numpy() for f in state.iceflow.discr_v.basis_fct]
    )
    integral = np.r_[
        0.0, np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(fine), dtype=np.float64)
    ]
    z = state.iceflow.discr_v.enthalpy.zeta.numpy()
    expected = -1000.0 * a * np.interp(z, fine, integral) - 0.2
    w, margin, _, _ = update_enthalpy_geometry(cfg, state)
    assert not margin.numpy().any()
    assert not hasattr(state, "W")
    np.testing.assert_allclose(
        w.numpy()[:, 2:-2, 4:-4],
        np.broadcast_to(expected[:, None, None], (11, 2, 24)),
        atol=3e-4,
    )
    before = state.thk.numpy().copy()
    enthalpy.initialize(cfg, state)
    state.tau_ref = tf.zeros_like(state.thk)
    enthalpy.update(cfg, state)
    np.testing.assert_array_equal(state.thk, before)
    assert np.isfinite(state.E.numpy()).all()


def test_fixed_geometry_ignores_stale_thickness_components():
    cfg = config(nz_e=5)
    del cfg.processes.thk
    state = column_state(cfg, np.full(5, -10.0))
    state.thk_components = object()  # A stale component must not select evolving mode.
    w, _, _, _ = update_enthalpy_geometry(cfg, state)
    np.testing.assert_array_equal(w, 0.0)


def test_fixed_geometry_initializes_fields_before_geometry():
    cfg = config(nz_e=5)
    del cfg.processes.thk
    state = column_state(cfg, np.full(5, -10.0))
    del state.E
    del state.enthalpy_geometry

    enthalpy.initialize(cfg, state)

    assert not hasattr(state, "thk_components")
    assert not state.enthalpy_geometry.options["evolving"]
    assert state.enthalpy_geometry.inflow == (None, None, None, None)
    assert state.E.shape == (5, *state.thk.shape)
    w, _, _, _ = update_enthalpy_geometry(cfg, state)
    np.testing.assert_array_equal(w, 0.0)


def test_restart_inflow_is_captured_from_the_restart_edges():
    from .test_transport_coupling import coupled

    cfg, state = coupled(boundary="dirichlet")
    restart_E = state.E.numpy() + 123.0
    state.E = tf.Variable(restart_E)
    enthalpy.initialize(cfg, state)
    state.E.assign_add(tf.ones_like(state.E) * 100.0)
    for edge, expected in zip(
        state.enthalpy_geometry.inflow,
        (
            restart_E[..., :1],
            restart_E[..., -1:],
            restart_E[..., :1, :],
            restart_E[..., -1:, :],
        ),
    ):
        np.testing.assert_array_equal(edge, expected)
