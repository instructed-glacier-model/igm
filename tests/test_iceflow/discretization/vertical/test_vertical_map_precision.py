"""Small scientific maps must not inherit reduced GEMM precision on GPUs."""

import numpy as np
import pytest
import tensorflow as tf

from igm.processes.iceflow.discretization.vertical.utils import apply_vertical_map


@pytest.mark.parametrize("dtype", [tf.float32, tf.float64])
def test_vertical_map_matches_independent_full_precision_sum(dtype):
    rng = np.random.default_rng(2026)
    M = rng.uniform(-0.5, 0.5, (11, 4)).astype(dtype.as_numpy_dtype)
    U = rng.uniform(20.0, 100.0, (4, 6, 32)).astype(dtype.as_numpy_dtype)
    expected = np.zeros((11, 6, 32), np.float64)
    for j in range(4):
        expected += M[:, j, None, None].astype(np.float64) * U[j].astype(np.float64)
    enabled = tf.config.experimental.tensor_float_32_execution_enabled()
    result = apply_vertical_map(tf.constant(M), tf.constant(U)).numpy()
    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-7 if dtype == tf.float32 else 1e-13,
        atol=2e-5 if dtype == tf.float32 else 1e-12,
    )
    assert tf.config.experimental.tensor_float_32_execution_enabled() == enabled
