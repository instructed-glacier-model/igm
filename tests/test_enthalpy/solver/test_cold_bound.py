#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""The lower temperature bound of the vertical enthalpy update."""

import numpy as np

from .helpers import column_state, config, temperature, vertical_step


def test_cold_forcing_and_cold_ice_are_kept_by_default():
    cfg = config()
    zeta = np.linspace(0.0, 1.0, cfg.processes.enthalpy.numerics.Nz)
    T = -10.0 - 25.0 * zeta  # -35 °C at the surface
    T[10] = -60.0
    state = column_state(cfg, T, dt=1.0e-6)
    vertical_step(cfg, state)

    T_new = temperature(cfg, state)[:, 6, 6]
    np.testing.assert_allclose(T_new[-1], -35.0, atol=1.0e-3)
    np.testing.assert_allclose(T_new[10], -60.0, atol=1.0e-2)


def test_ice_is_raised_to_the_bound():
    cfg = config()
    cfg.processes.enthalpy.thermal.T_min = 243.15
    zeta = np.linspace(0.0, 1.0, cfg.processes.enthalpy.numerics.Nz)
    state = column_state(cfg, -10.0 - 25.0 * zeta, dt=1.0e-6)
    vertical_step(cfg, state)

    np.testing.assert_allclose(temperature(cfg, state).min(), -30.0, atol=1.0e-3)
