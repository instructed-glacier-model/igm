import re

import numpy as np
import pytest
import tensorflow as tf
from omegaconf import OmegaConf

from igm.processes.iceflow.bcs.periodic_ns import PeriodicNS
from igm.processes.iceflow.bcs.periodic_we import PeriodicWE
from igm.processes.iceflow.hessian.operators import (
    ADOperator,
    BandedADOperator,
    MOLHOBandedADOperator,
    SSABandedADOperator,
)
from igm.processes.iceflow.hessian.operators.banded import (
    COMPONENT_CENTER_KEY,
)
from igm.processes.iceflow.hessian.preconditioners import (
    ComponentBlockJacobiPreconditioner,
    SSABlockJacobiPreconditioner,
    build_preconditioner,
)
from igm.processes.iceflow.mappings.identity import MappingIdentity
from igm.processes.iceflow.optimizers.cg_newton import OptimizerCGNewton
from igm.processes.iceflow.optimizers.interfaces.cg_newton import (
    InterfaceCGNewton,
)
from igm.processes.iceflow.optimizers.line_searches import LineSearches


def test_cg_newton_replaces_nonfinite_or_non_descent_direction():
    shape = (1, 1, 1, 1)
    mapping = MappingIdentity([], tf.zeros(shape), tf.zeros(shape), precision="single")
    optimizer = OptimizerCGNewton(
        cost_fn=lambda U, V, inputs: tf.reduce_sum(U * U + V * V),
        map=mapping,
        print_cost=False,
        precision="single",
        preconditioner="none",
    )
    gradient = tf.constant([1.0, -2.0])

    direction, _ = optimizer._force_descent(
        tf.constant([float("nan"), 1.0]), gradient, tf.zeros_like(gradient)
    )
    np.testing.assert_allclose(direction, -gradient)

    direction, _ = optimizer._force_descent(gradient, gradient, tf.zeros_like(gradient))
    np.testing.assert_allclose(direction, -gradient)


@pytest.mark.parametrize(
    ("invalid_product", "expected_iterations", "finite_residual"),
    [(float("nan"), 0, False), (-1.0, 1, True)],
)
def test_cg_newton_rejects_invalid_cg_curvature(
    invalid_product, expected_iterations, finite_residual
):
    shape = (1, 1, 1, 1)
    mapping = MappingIdentity([], tf.zeros(shape), tf.zeros(shape), precision="single")
    optimizer = OptimizerCGNewton(
        cost_fn=lambda U, V, inputs: tf.reduce_sum(U * U + V * V),
        map=mapping,
        print_cost=False,
        precision="single",
        preconditioner="none",
    )
    optimizer.operator.hvp = lambda inputs, vector, damping: invalid_product * vector
    rhs = tf.constant([1.0, -2.0])

    direction, iterations, relative_residual = optimizer._cg_solve(
        b=rhs,
        x0=tf.zeros_like(rhs),
        iter_max=tf.constant(5),
        tol=tf.constant(1.0e-10),
        inputs=tf.zeros([1, 1, 1, 1, 1]),
        damping=tf.constant(0.0),
    )

    np.testing.assert_allclose(direction, 0.0)
    assert int(iterations) == expected_iterations
    assert bool(tf.math.is_finite(relative_residual)) is finite_residual
    if finite_residual:
        assert float(relative_residual) == pytest.approx(1.0)


def _cold_restart_optimizer(interval):
    shape = (1, 1, 1, 1)
    mapping = MappingIdentity([], tf.ones(shape), -tf.ones(shape), precision="single")
    optimizer = OptimizerCGNewton(
        cost_fn=lambda U, V, inputs: tf.reduce_sum(U * U + V * V),
        map=mapping,
        print_cost=False,
        precision="single",
        preconditioner="none",
        cold_restart_interval=interval,
    )
    return optimizer, mapping


def test_cg_newton_cold_restart_uses_physical_time_interval():
    optimizer, mapping = _cold_restart_optimizer(1.0)
    optimizer._p_prev = tf.Variable([3.0, -4.0])

    optimizer.cold_restart(tf.constant(2000.0), init=True)
    optimizer.cold_restart(tf.constant(2000.5))
    np.testing.assert_allclose(mapping.U, 1.0)

    optimizer.cold_restart(tf.constant(2001.0))
    np.testing.assert_allclose(mapping.U, 0.0)
    np.testing.assert_allclose(mapping.V, 0.0)
    np.testing.assert_allclose(optimizer._p_prev, 0.0)

    mapping.U.assign(tf.ones_like(mapping.U) * 3.0)
    optimizer.cold_restart(tf.constant(2001.0))
    np.testing.assert_allclose(mapping.U, 3.0)


def test_cg_newton_cold_restart_schedule_does_not_drift():
    optimizer, mapping = _cold_restart_optimizer(1.0)

    optimizer.cold_restart(tf.constant(2000.0), init=True)
    optimizer.cold_restart(tf.constant(2001.05))
    mapping.U.assign(tf.ones_like(mapping.U) * 4.0)

    # The next restart remains anchored at 2002.0 rather than drifting to
    # 2002.05 because the preceding timestep overshot its boundary.
    optimizer.cold_restart(tf.constant(2002.02))
    np.testing.assert_allclose(mapping.U, 0.0)


def test_cg_newton_cold_restart_is_disabled_by_default():
    optimizer, mapping = _cold_restart_optimizer(0.0)

    optimizer.cold_restart(tf.constant(2000.0), init=True)
    optimizer.cold_restart(tf.constant(2010.0))

    np.testing.assert_allclose(mapping.U, 1.0)
    assert optimizer._last_cold_restart_time is None


@pytest.mark.parametrize("line_search_compile", [True, False])
@pytest.mark.parametrize("preconditioner", ["none", "block_jacobi"])
def test_cg_newton_solves_coupled_quadratic(
    line_search_compile,
    preconditioner,
):
    """A Newton step should solve a positive-definite quadratic with CG."""
    dtype = tf.float64
    shape = (1, 1, 1, 3)
    initial = tf.constant([-1.0, 0.5, 2.0, -2.0, 1.0, 0.0], dtype=dtype)
    target = tf.constant([1.5, -2.0, 0.75, 3.0, -1.0, 2.5], dtype=dtype)

    # Symmetric strict diagonal dominance makes this Hessian positive definite.
    hessian = tf.constant(
        [
            [4.0, 1.0, 0.0, 0.5, 0.0, 0.0],
            [1.0, 5.0, 1.0, 0.0, 0.5, 0.0],
            [0.0, 1.0, 4.0, 0.0, 0.0, 0.5],
            [0.5, 0.0, 0.0, 3.0, 0.5, 0.0],
            [0.0, 0.5, 0.0, 0.5, 4.0, 0.5],
            [0.0, 0.0, 0.5, 0.0, 0.5, 3.0],
        ],
        dtype=dtype,
    )

    mapping = MappingIdentity(
        [],
        tf.reshape(initial[:3], shape),
        tf.reshape(initial[3:], shape),
        precision="double",
    )

    def quadratic_energy(U, V, inputs):
        del inputs
        x = tf.concat([tf.reshape(U, [-1]), tf.reshape(V, [-1])], axis=0)
        error = x - target
        return 0.5 * tf.tensordot(error, tf.linalg.matvec(hessian, error), axes=1)

    optimizer = OptimizerCGNewton(
        cost_fn=quadratic_energy,
        map=mapping,
        print_cost=False,
        precision="double",
        line_search_method="armijo",
        line_search_compile=line_search_compile,
        iter_max=1,
        damping=0.0,
        cg_max_iter=6,
        cg_tol=1.0e-12,
        warm_start=False,
        preconditioner=preconditioner,
    )

    inputs = tf.zeros([1, 1, 1, 1, 1], dtype=dtype)
    initial_cost = float(quadratic_energy(*mapping.get_UV(inputs), inputs))
    optimizer.minimize(inputs)

    solution = mapping.flatten_theta(mapping.get_theta())
    final_cost = float(quadratic_energy(*mapping.get_UV(inputs), inputs))

    np.testing.assert_allclose(
        solution.numpy(), target.numpy(), rtol=1.0e-9, atol=1.0e-9
    )
    assert final_cost < 1.0e-18
    assert final_cost < initial_cost
    assert 1 < int(optimizer.last_cg_iterations.numpy()) <= 6
    assert float(optimizer.last_cg_relative_residual.numpy()) < 1.0e-10


def test_autodiff_cg_reuses_graph_for_nested_energy_with_runtime_inputs(monkeypatch):
    shape = (1, 2, 6, 7)
    zeros = tf.zeros(shape)
    mapping = MappingIdentity([], zeros, zeros, precision="single")

    @tf.function
    def energy(U, V, inputs):
        weights = tf.unstack(inputs, axis=-1)[0][:, tf.newaxis]
        return 0.5 * tf.reduce_sum(weights * ((U - 1.0) ** 2 + (V + 1.0) ** 2))

    optimizer = OptimizerCGNewton(
        cost_fn=energy,
        map=mapping,
        print_cost=False,
        iter_max=1,
        damping=1.0,
        preconditioner="none",
    )
    cg_solve = optimizer._cg_solve
    cg_args = {}

    def record_cg_args(**kwargs):
        cg_args.update(kwargs)
        return cg_solve(**kwargs)

    monkeypatch.setattr(optimizer, "_cg_solve", record_cg_args)
    for weight in (1.0, 4.0, 2.0):
        mapping.set_theta([zeros, zeros])
        optimizer.minimize(tf.fill((1, 6, 7, 3), weight))
        expected = weight / (weight + 1.0)
        np.testing.assert_allclose(mapping.U, expected, rtol=1.0e-6)
        np.testing.assert_allclose(mapping.V, -expected, rtol=1.0e-6)

    assert cg_solve.experimental_get_tracing_count() == 1
    concrete = cg_solve.get_concrete_function(**cg_args)
    assert not concrete.function_def.attr["_XlaMustCompile"].b


@pytest.mark.parametrize("operator_kind", ["autodiff", "banded"])
@pytest.mark.parametrize(
    ("line_search", "compiled"),
    [("armijo", False), ("armijo", True), ("hager-zhang", True), ("wolfe", True)],
)
@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("warm_start", [False, True])
def test_repeated_solves_use_current_inputs_without_retracing(
    operator_kind, line_search, compiled, precision, warm_start
):
    dtype = tf.float32 if precision == "single" else tf.float64
    tolerance = 1.0e-6 if precision == "single" else 1.0e-10
    shape = (1, 1, 2, 3)
    mapping = MappingIdentity(
        [], tf.zeros(shape, dtype), tf.zeros(shape, dtype), precision=precision
    )

    def energy(U, V, inputs):
        scale = inputs[0, 0, 0, 0, 0]
        return 0.5 * scale * tf.reduce_sum((U - scale) ** 2 + (V + scale) ** 2)

    operator_cls = ADOperator if operator_kind == "autodiff" else SSABandedADOperator
    probe_options = {} if operator_cls is ADOperator else {"probe_mode": "autodiff"}
    operator = operator_cls(energy, mapping, precision=precision, **probe_options)
    optimizer = OptimizerCGNewton(
        cost_fn=energy,
        map=mapping,
        operator=operator,
        precision=precision,
        print_cost=False,
        line_search_method=line_search,
        line_search_compile=compiled,
        iter_max=1,
        damping=0.0,
        preconditioner="none",
        warm_start=warm_start,
    )
    compiled_search = (
        optimizer.line_search.search_result
        if line_search == "hager-zhang"
        else optimizer.line_search.search
    )
    trace_counts = []
    for scale in [1.0, 4.0, 2.0, 7.0, 3.0]:
        mapping.set_theta([tf.zeros(shape, dtype), tf.zeros(shape, dtype)])
        optimizer.minimize(tf.fill([1, 1, 1, 2, 3], tf.constant(scale, dtype)))
        np.testing.assert_allclose(mapping.U, scale, rtol=tolerance, atol=tolerance)
        np.testing.assert_allclose(mapping.V, -scale, rtol=tolerance, atol=tolerance)
        trace_counts.append(
            (
                optimizer._cg_solve.experimental_get_tracing_count(),
                compiled_search.experimental_get_tracing_count(),
            )
        )
    assert trace_counts == [trace_counts[0]] * len(trace_counts)


@pytest.mark.parametrize(
    "operator_cls", [ADOperator, SSABandedADOperator, MOLHOBandedADOperator]
)
@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("warm_start", [False, True])
def test_repeated_solves_use_current_and_adapted_damping(
    operator_cls, precision, warm_start
):
    dtype = tf.float32 if precision == "single" else tf.float64
    tolerance = 1.0e-6 if precision == "single" else 1.0e-10
    nz = 2 if operator_cls is MOLHOBandedADOperator else 1
    shape = (1, nz, 2, 3)
    mapping = MappingIdentity(
        [], tf.zeros(shape, dtype), tf.zeros(shape, dtype), precision=precision
    )

    def energy(U, V, inputs):
        del inputs
        return 0.5 * tf.reduce_sum((U - 1.0) ** 2 + (V + 1.0) ** 2)

    probe_options = {} if operator_cls is ADOperator else {"probe_mode": "autodiff"}
    optimizer = OptimizerCGNewton(
        cost_fn=energy,
        map=mapping,
        operator=operator_cls(energy, mapping, precision, **probe_options),
        precision=precision,
        print_cost=False,
        iter_max=2,
        damping_adaptive=True,
        damping_down=0.25,
        preconditioner="none",
        warm_start=warm_start,
    )
    for damping in [2.0, 4.0, 1.0]:
        mapping.set_theta([tf.zeros(shape, dtype), tf.zeros(shape, dtype)])
        optimizer.update_parameters(iter_max=2, damping=tf.constant(damping, dtype))
        optimizer.minimize(tf.zeros([1, 1, 1, 2, 3], dtype))
        # Both Armijo searches accept alpha=1; the second step uses damping/4.
        expected = 1.0 - damping / (1.0 + damping) * (damping / 4) / (1 + damping / 4)
        np.testing.assert_allclose(mapping.U, expected, rtol=tolerance, atol=tolerance)
        np.testing.assert_allclose(mapping.V, -expected, rtol=tolerance, atol=tolerance)
    assert optimizer._cg_solve.experimental_get_tracing_count() == 1


@pytest.mark.parametrize(
    "operator_cls", [ADOperator, SSABandedADOperator, MOLHOBandedADOperator]
)
@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("line_search", ["armijo", "hager-zhang"])
def test_repeated_nonlinear_solves_with_backtracking(
    operator_cls, precision, line_search
):
    dtype = tf.float32 if precision == "single" else tf.float64
    tolerance = 2.0e-4 if precision == "single" else 1.0e-8
    nz = 2 if operator_cls is MOLHOBandedADOperator else 1
    shape = (1, nz, 3, 4)
    pattern = tf.reshape(
        tf.linspace(tf.cast(0.5, dtype), tf.cast(1.5, dtype), 12), [1, 1, 3, 4]
    )
    mapping = MappingIdentity(
        [], tf.zeros(shape, dtype), tf.zeros(shape, dtype), precision
    )

    def energy(U, V, inputs):
        target = inputs[0, 0, 0, 0, 0] * pattern
        errors = tf.concat([U - target, V + target], axis=1)
        dx = errors[..., 1:] - errors[..., :-1]
        dy = errors[..., 1:, :] - errors[..., :-1, :]
        return (
            0.5 * tf.reduce_sum(errors**2)
            + 0.05 * tf.reduce_sum(errors**4)
            + 0.1 * (tf.reduce_sum(dx**2) + tf.reduce_sum(dy**2))
        )

    probe_options = {} if operator_cls is ADOperator else {"probe_mode": "autodiff"}
    optimizer = OptimizerCGNewton(
        energy,
        mapping,
        operator=operator_cls(energy, mapping, precision, **probe_options),
        precision=precision,
        print_cost=False,
        line_search_method=line_search,
        iter_max=12,
        damping=0.01,
        damping_adaptive=True,
        damping_min=1.0e-8,
        preconditioner="none" if operator_cls is ADOperator else "block_jacobi",
        cg_max_iter=60,
        cg_tol=1.0e-6 if precision == "single" else 1.0e-10,
        warm_start=True,
    )
    # Oversized Hager-Zhang trials exercise bracketing.
    optimizer.line_search.step_size_initial = (
        4.0 if line_search == "hager-zhang" else 1.0
    )
    traces = []
    for scale in [1.0, -0.5, 1.25]:
        inputs = tf.fill([1, 1, 1, 3, 4], tf.constant(scale, dtype))
        costs = optimizer.minimize(inputs).numpy()
        expected = tf.broadcast_to(scale * pattern, shape).numpy()
        np.testing.assert_allclose(mapping.U, expected, rtol=tolerance, atol=tolerance)
        np.testing.assert_allclose(mapping.V, -expected, rtol=tolerance, atol=tolerance)
        assert np.all(np.diff(costs) <= tolerance * max(1.0, costs[0]))
        traces.append(optimizer._cg_solve.experimental_get_tracing_count())
    assert traces == [traces[0]] * len(traces)


@pytest.mark.parametrize("periodic", [False, True], ids=["local", "periodic"])
@pytest.mark.parametrize("nz", [1, 2], ids=["ssa", "molho"])
def test_banded_hvp_and_block_jacobi_match_quadratic(nz, periodic):
    dtype = tf.float64
    shape = (1, nz, 5, 5)
    rng = np.random.default_rng(12)
    u0 = tf.constant(rng.normal(size=shape), dtype=dtype)
    v0 = tf.constant(rng.normal(size=shape), dtype=dtype)
    bcs = [PeriodicNS(), PeriodicWE()] if periodic else []
    mapping = MappingIdentity(bcs, u0, v0, precision="double")

    def local_quadratic(U, V, inputs):
        del inputs
        components = tf.concat([U, V], axis=1)
        point_energy = 0.5 * tf.reduce_sum(components * components)
        point_energy += 0.1 * tf.reduce_sum(
            tf.square(tf.reduce_sum(components, axis=1))
        )
        dx = components[:, :, :, 1:] - components[:, :, :, :-1]
        dy = components[:, :, 1:, :] - components[:, :, :-1, :]
        return point_energy + 0.25 * (tf.reduce_sum(dx * dx) + tf.reduce_sum(dy * dy))

    inputs = tf.zeros([1, 1, 1, 1, 1], dtype=dtype)
    damping = tf.constant(1.0e-15, dtype=dtype)
    exact = ADOperator(local_quadratic, mapping, precision="double")
    operator_cls = SSABandedADOperator if nz == 1 and not periodic else BandedADOperator
    banded = operator_cls(
        local_quadratic,
        mapping,
        precision="double",
        probe_mode="fd",
        verify_stencil=False,
    )
    banded.prepare(inputs, damping)
    assembled = banded.assemble_bands(inputs, damping)
    if nz == 1 and not periodic:
        assert set(assembled) == {
            ("u", "u"),
            ("u", "v"),
            ("v", "u"),
            ("v", "v"),
        }
    else:
        assert set(assembled) == {COMPONENT_CENTER_KEY}
        assert assembled[COMPONENT_CENTER_KEY].shape == (
            1,
            2 * nz,
            2 * nz,
            5,
            5,
        )

    vector = tf.constant(rng.normal(size=2 * np.prod(shape)), dtype=dtype)
    exact_hvp = exact.hvp(inputs, vector, damping)
    banded_hvp = banded.hvp(inputs, vector, damping)
    relative_error = tf.norm(exact_hvp - banded_hvp) / tf.norm(exact_hvp)

    assert float(relative_error.numpy()) < 1.0e-8

    preconditioner = build_preconditioner(
        "block_jacobi",
        mapping,
        precision="double",
        layout=banded.preconditioner_layout,
    )
    if nz == 1 and not periodic:
        assert isinstance(preconditioner, SSABlockJacobiPreconditioner)
    else:
        assert isinstance(preconditioner, ComponentBlockJacobiPreconditioner)
    preconditioner.set_operator(banded)
    preconditioner.update(inputs, damping)
    if nz == 1 and not periodic:
        assert preconditioner.inverse_center.shape == (1, 2, 2, 5, 5)
        assert not hasattr(preconditioner, "_fine_vars")
    preconditioned = preconditioner.apply(vector)
    assert bool(tf.reduce_all(tf.math.is_finite(preconditioned)))
    assert preconditioned.shape == vector.shape
    assert float(tf.tensordot(vector, preconditioned, axes=1)) > 0.0

    exact_preconditioner = build_preconditioner(
        "block_jacobi", mapping, precision="double"
    )
    exact_preconditioner.set_operator(exact)
    exact_preconditioner.update(inputs, damping)
    np.testing.assert_allclose(
        exact_preconditioner.apply(vector).numpy(),
        preconditioner.apply(vector).numpy(),
        rtol=1.0e-7,
        atol=1.0e-9,
    )


@pytest.mark.parametrize(
    ("nz", "periodic", "expected_type"),
    [
        (1, False, SSABandedADOperator),
        (1, True, BandedADOperator),
        (2, False, BandedADOperator),
    ],
)
def test_banded_operator_dispatch(nz, periodic, expected_type):
    shape = (1, nz, 3, 3)
    bcs = [PeriodicNS(), PeriodicWE()] if periodic else []
    mapping = MappingIdentity(
        bcs,
        tf.zeros(shape, tf.float64),
        tf.zeros(shape, tf.float64),
        precision="double",
    )
    cfg = OmegaConf.create(
        {
            "processes": {
                "iceflow": {
                    "numerics": {"precision": "double"},
                    "cg_newton": {
                        "hvp_mode": "banded",
                        "hvp_verify": False,
                        "probe_mode": "fd",
                        "probe_batch": 0,
                    },
                }
            }
        }
    )

    def cost(U, V, inputs):
        del inputs
        return tf.reduce_sum(U * U + V * V)

    operator = InterfaceCGNewton._build_operator(cfg, cost, mapping)
    assert isinstance(operator, expected_type)

    optimizer = OptimizerCGNewton(
        cost_fn=cost,
        map=mapping,
        operator=operator,
        preconditioner="block_jacobi",
        precision="double",
        print_cost=False,
    )
    expected_preconditioner = (
        SSABlockJacobiPreconditioner
        if expected_type is SSABandedADOperator
        else ComponentBlockJacobiPreconditioner
    )
    assert isinstance(optimizer.preconditioner, expected_preconditioner)


def test_molho_banded_operator_dispatch():
    shape = (1, 2, 3, 5)
    mapping = MappingIdentity(
        [],
        tf.zeros(shape, tf.float64),
        tf.zeros(shape, tf.float64),
        precision="double",
    )
    cfg = OmegaConf.create(
        {
            "processes": {
                "iceflow": {
                    "numerics": {
                        "precision": "double",
                        "basis_vertical": "molho",
                    },
                    "cg_newton": {
                        "hvp_mode": "banded",
                        "hvp_verify": False,
                        "probe_mode": "autodiff",
                        "probe_batch": 0,
                    },
                }
            }
        }
    )

    def cost(U, V, inputs):
        del inputs
        return tf.reduce_sum(U * U + V * V)

    assert isinstance(
        InterfaceCGNewton._build_operator(cfg, cost, mapping),
        MOLHOBandedADOperator,
    )


def test_two_component_block_jacobi_uses_elementwise_inverse(monkeypatch):
    dtype = tf.float64
    shape = (1, 1, 2, 2)
    mapping = MappingIdentity(
        [],
        tf.zeros(shape, dtype=dtype),
        tf.zeros(shape, dtype=dtype),
        precision="double",
    )
    center = np.array(
        [
            [
                [[4.0, 5.0], [6.0, 7.0]],
                [[1.0, 0.5], [0.25, 0.75]],
            ],
            [
                [[0.5, 1.5], [0.75, 0.25]],
                [[3.0, 4.0], [5.0, 6.0]],
            ],
        ],
        dtype=np.float64,
    )[np.newaxis]
    bands = np.zeros((9, 1, 2, 2, 2, 2), dtype=np.float64)
    bands[0] = center

    class CenterOperator:
        def hvp(self, inputs, vector, damping):
            del inputs, damping
            return vector

        def assemble_bands(self, inputs, damping):
            del inputs, damping
            return {"component_blocks": tf.constant(bands)}

    def fail_eigh(*args, **kwargs):
        del args, kwargs
        raise AssertionError("SSA block inversion must not call tf.linalg.eigh")

    preconditioner = build_preconditioner("block_jacobi", mapping, precision="double")
    preconditioner.set_operator(CenterOperator())
    monkeypatch.setattr(tf.linalg, "eigh", fail_eigh)
    preconditioner.update(
        tf.zeros([1, 1, 1, 1, 1], dtype=dtype),
        tf.constant(0.0, dtype=dtype),
    )

    matrices = np.moveaxis(center[0], (0, 1), (-2, -1))
    expected = np.moveaxis(np.linalg.inv(matrices), (-2, -1), (0, 1))[np.newaxis]
    np.testing.assert_allclose(
        preconditioner.inverse_center.numpy(),
        expected,
        rtol=1.0e-12,
        atol=1.0e-12,
    )


def test_non_armijo_line_search_remains_compiled():
    dtype = tf.float64
    shape = (1, 1, 1, 1)
    mapping = MappingIdentity(
        [],
        tf.zeros(shape, dtype=dtype),
        tf.zeros(shape, dtype=dtype),
        precision="double",
    )

    def quadratic_energy(U, V, inputs):
        del inputs
        return tf.reduce_sum(tf.square(U) + tf.square(V))

    line_search_name = next(name for name in LineSearches if name != "armijo")
    optimizer = OptimizerCGNewton(
        cost_fn=quadratic_energy,
        map=mapping,
        print_cost=False,
        precision="double",
        line_search_method=line_search_name,
        line_search_compile=False,
        preconditioner="none",
    )

    assert optimizer.line_search_compile


def test_timing_output_matches_convergence_parser(capsys):
    dtype = tf.float64
    shape = (1, 1, 1, 1)
    mapping = MappingIdentity(
        [],
        tf.zeros(shape, dtype=dtype),
        tf.zeros(shape, dtype=dtype),
        precision="double",
    )

    def quadratic_energy(U, V, inputs):
        del inputs
        return 0.5 * tf.reduce_sum(tf.square(U - 1.0) + tf.square(V + 1.0))

    optimizer = OptimizerCGNewton(
        cost_fn=quadratic_energy,
        map=mapping,
        print_cost=False,
        print_timing=True,
        precision="double",
        iter_max=1,
        damping=0.0,
        cg_max_iter=2,
        cg_tol=1.0e-12,
        warm_start=False,
        preconditioner="none",
    )
    optimizer.minimize(tf.zeros([1, 1, 1, 1, 1], dtype=dtype))

    assert re.search(
        r"\[timing\] iter=\s*0 .*?cg=[\d.]+s\(\d+it.*?total=[\d.]+s",
        capsys.readouterr().out,
    )


@pytest.mark.parametrize(
    "removed_kind",
    ["exact_line_x", "ssa_line_x", "ssa_line_x_secant", "multigrid"],
)
def test_removed_preconditioners_fail_loudly(removed_kind):
    dtype = tf.float64
    shape = (1, 1, 2, 3)
    mapping = MappingIdentity(
        [],
        tf.zeros(shape, dtype=dtype),
        tf.zeros(shape, dtype=dtype),
        precision="double",
    )

    with pytest.raises(ValueError, match="none.*block_jacobi"):
        build_preconditioner(removed_kind, mapping, precision="double")
