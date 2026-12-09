#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

import numpy as np
from oggm import cfg as oggm_cfg
from oggm.core.massbalance import LinearMassBalance

from igm.instructed_oggm import SLIDINGCO, IGM_Model2D


def _valley_glacier() -> IGM_Model2D:
    oggm_cfg.initialize_minimal(logging_level="WARNING")
    ny, nx, dx = 40, 80, 100.0
    x = np.arange(nx) * dx
    y = np.arange(ny) * dx
    X, Y = np.meshgrid(x, y)
    bed = 3600.0 - 0.15 * X + 2.0e-3 * (Y - Y.mean()) ** 2
    across = np.clip(180.0 - 1.0e-2 * (Y - Y.mean()) ** 2, 0.0, None)
    thick = np.where(bed > 2800.0, across, 0.0)
    return IGM_Model2D(
        bed,
        init_ice_thick=thick,
        dx=dx,
        mb_model=LinearMassBalance(ela_h=3000.0),
        y0=0.0,
        mb_filter=thick > 0,
        x=x,
        y=y,
    )


def test_the_coupling_evolves_the_glacier_with_the_frozen_pretrained_emulator():
    model = _valley_glacier()
    weights = [theta.numpy() for theta in model.state.iceflow.mapping.get_theta()]
    volume = model.ice_thick.sum()

    model.run_until(10)

    assert model.ice_thick.dtype == np.float64
    assert np.all(np.isfinite(model.ice_thick)) and np.all(model.ice_thick >= 0.0)
    assert model.ice_thick.sum() != volume
    speed = np.hypot(model.state.ubar.numpy(), model.state.vbar.numpy())
    assert np.all(np.isfinite(speed)) and 1.0 < speed.max() < 500.0
    tau_ref = SLIDINGCO * 100.0 ** (1.0 / 3.0)
    np.testing.assert_allclose(model.state.tau_ref.numpy(), tau_ref, rtol=1e-6)
    for before, theta in zip(weights, model.state.iceflow.mapping.get_theta()):
        np.testing.assert_array_equal(before, theta.numpy())
