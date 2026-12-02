#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Slope limiters of the explicit thickness transport."""

import numpy as np
import pytest
import tensorflow as tf

from igm.utils.grad.compute_divflux_slope_limiter import (
    compute_divflux_slope_limiter,
    maxmod,
    minmod,
)


@pytest.mark.parametrize(
    "a, b, smaller, larger",
    [
        (2.0, 2.0, 2.0, 2.0),
        (-2.0, -2.0, -2.0, -2.0),
        (1.0, 3.0, 1.0, 3.0),
        (-3.0, -1.0, -1.0, -3.0),
        (1.0, -1.0, 0.0, 0.0),
        (0.0, 2.0, 0.0, 0.0),
    ],
)
def test_minmod_and_maxmod(a, b, smaller, larger):
    a, b = tf.constant(a), tf.constant(b)

    assert float(minmod(a, b)) == smaller
    assert float(maxmod(a, b)) == larger


@pytest.mark.parametrize("slope_type", ["superbee", "minmod"])
def test_a_linear_profile_is_reconstructed_exactly(slope_type):
    # Linear thickness and velocity: the limited slopes equal the slope of the
    # profile, so the face fluxes, and their divergence d(uH)/dx, are exact.
    dx = 100.0
    x = np.arange(40, dtype=np.float32) * dx
    thk = tf.constant(np.tile(100.0 + 0.1 * x, (4, 1)))
    u = tf.constant(np.tile(10.0 + 0.05 * x, (4, 1)))
    divflux = compute_divflux_slope_limiter(
        u, tf.zeros_like(u), thk, dx, dx, 0.0, slope_type=slope_type
    )

    exact = 0.05 * (100.0 + 0.1 * x) + (10.0 + 0.05 * x) * 0.1
    np.testing.assert_allclose(divflux[1, 2:-2], exact[2:-2], rtol=1.0e-5)
