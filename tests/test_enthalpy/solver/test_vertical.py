#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Unit tests for vertical enthalpy solver components."""

import pytest
import numpy as np
import tensorflow as tf

from igm.processes.enthalpy.solver.vertical.utils.assembly import assemble_system

# Data type
dtype = tf.float32


@pytest.fixture
def simple_grid():
    """Simple 5-level grid for testing."""
    nz, ny, nx = 5, 2, 2
    return {
        "E": tf.ones((nz, ny, nx), dtype=dtype) * 1000.0,
        "dt": tf.constant(1.0, dtype=dtype),
        "dz": tf.ones((nz - 1, ny, nx), dtype=dtype) * 100.0,
        "w": tf.zeros((nz, ny, nx), dtype=dtype),
        "K": tf.ones((nz - 1, ny, nx), dtype=dtype) * 1e-6,
        "f": tf.zeros((nz, ny, nx), dtype=dtype),
        "BCB": tf.ones((ny, nx), dtype=dtype),
        "VB": tf.zeros((ny, nx), dtype=dtype),
        "VS": tf.zeros((ny, nx), dtype=dtype),
    }


def test_assembly_shapes(simple_grid) -> None:
    """Test output shapes of assembled system."""
    L, M, U, R = assemble_system(**simple_grid)

    nz, ny, nx = 5, 2, 2
    assert L.shape == (nz - 1, ny, nx)
    assert M.shape == (nz, ny, nx)
    assert U.shape == (nz - 1, ny, nx)
    assert R.shape == (nz, ny, nx)


@pytest.mark.parametrize("bc_type", [0, 1])
def test_assembly_boundary_conditions(simple_grid, bc_type: int) -> None:
    """Test Dirichlet (0) and Neumann (1) BC assembly."""
    simple_grid["BCB"] = tf.ones((2, 2), dtype=dtype) * bc_type
    L, M, U, R = assemble_system(**simple_grid)

    if bc_type == 0:  # Dirichlet
        np.testing.assert_array_equal(M[0].numpy(), 1.0)
        np.testing.assert_array_equal(U[0].numpy(), 0.0)
    else:  # Neumann
        np.testing.assert_array_equal(M[0].numpy(), -1.0)
        np.testing.assert_array_equal(U[0].numpy(), 1.0)
