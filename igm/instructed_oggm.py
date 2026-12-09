"""OGGM 2D glacier model driven by IGM's ice flow.

IGM_Model2D is an OGGM Model2D, like oggm.core.sia2d.Upstream2D, whose ice flow
is IGM's pretrained DahuNet emulator, frozen. At each time step, the emulator
gives the depth-averaged velocities, and the ice thickness follows from mass
conservation with OGGM's surface mass balance.

Code written by: Julien Jehl, Fabien Maussion, Guillaume Jouvet, and Thomas Gregov
"""

import os
from typing import Callable, Optional

import numpy as np
import tensorflow as tf
from oggm import utils
from oggm.cfg import SEC_IN_YEAR
from oggm.core.sia2d import Model2D, filter_ice_border
from omegaconf import DictConfig

import igm
from igm.common import State
from igm.common.aliases import load_aliases_from_core_cfg
from igm.common.runner.configuration.utils import load_yaml_recursive
from igm.processes import iceflow
from igm.utils.grad.compute_divflux import compute_divflux

# Weertman friction of the coupling, in the former slidingco units (MPa m^(-1/3) yr^(1/3))
SLIDINGCO = 0.045

# Pretrained DahuNet emulator, frozen: its numerics, and no training at all
NUMERICS = {"Nz": 2, "basis_vertical": "molho", "basis_horizontal": "q1"}
EMULATOR = {
    "mapping": "network",
    "network": {"pretrained": True, "pretrained_path": "dahunet_mini.keras"},
    "nbit_init": 0,
    "nbit": 0,
    "retrain_freq": 0,
}


def iceflow_config() -> DictConfig:
    """IGM default configuration with the frozen DahuNet emulator."""
    cfg = load_yaml_recursive(os.path.join(igm.__path__[0], "conf"))
    # The conf tree includes assimilations/pretraining, which would skip the ice flow
    cfg.assimilations = {}
    cfg.processes.iceflow.numerics.merge_with(NUMERICS)
    cfg.processes.iceflow.unified.merge_with(EMULATOR)
    return cfg


class IGM_Model2D(Model2D):
    """OGGM 2D model whose ice flow is IGM's frozen DahuNet emulator."""

    def __init__(
        self,
        bed_topo: np.ndarray,
        init_ice_thick: Optional[np.ndarray] = None,
        dx: Optional[float] = None,
        mb_model=None,
        y0: float = 0.0,
        glen_a: Optional[float] = None,
        mb_elev_feedback: str = "annual",
        cfl: float = 0.25,
        max_dt: float = SEC_IN_YEAR,
        ice_thick_filter: Optional[
            Callable[[np.ndarray], np.ndarray]
        ] = filter_ice_border,
        mb_filter: Optional[np.ndarray] = None,
        x: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
    ) -> None:
        """Create a new 2D model from gridded data.

        Parameters
        ----------
        bed_topo : 2d array
            the topography (m)
        init_ice_thick : 2d array (optional)
            the initial ice thickness (default is zero everywhere)
        dx : float
            map resolution (m), the same along x and y
        mb_model : oggm.core.massbalance model
            the mass balance model to use for the simulation
        y0 : float
            the starting year
        glen_a : float
            Glen's flow law parameter A (Pa-3 s-1, default cfg.PARAMS['glen_a'])
        mb_elev_feedback : str (default: 'annual')
            when to update the mass balance model ('annual', 'monthly', or
            'always')
        cfl : float (default: 0.25)
            CFL number of the explicit thickness update
        max_dt : float (default: one year)
            maximum time step (s)
        ice_thick_filter : func
            function to apply to the ice thickness *after* each time step.
            Set to None for doing nothing.
        mb_filter : 2d array
            mask where positive mass balance is allowed
        x, y : 1d arrays (optional)
            coordinates of the grid (m), default regularly spaced by dx from 0
        """
        super().__init__(
            bed_topo,
            init_ice_thick=init_ice_thick,
            dx=dx,
            mb_model=mb_model,
            y0=y0,
            glen_a=glen_a,
            mb_elev_feedback=mb_elev_feedback,
            ice_thick_filter=ice_thick_filter,
            mb_filter=mb_filter,
        )
        self.cfl = cfl
        self.max_dt = max_dt

        self.cfg = iceflow_config()
        State.register_aliases(load_aliases_from_core_cfg(self.cfg.core.aliases))
        self.state = self._initial_state(x, y)
        iceflow.initialize(self.cfg, self.state)

    def _initial_state(self, x: Optional[np.ndarray], y: Optional[np.ndarray]) -> State:
        """IGM state of the glacier (IGM fields are float32, OGGM arrays float64)."""
        state = State()
        state.thk = tf.Variable(self.ice_thick.astype(np.float32))
        state.usurf = tf.Variable(self.surface_h.astype(np.float32))
        state.smb = tf.Variable(tf.zeros_like(state.thk))

        # Glen's A from Pa-3 s-1 to MPa-3 yr-1
        state.arrhenius = tf.ones_like(state.thk) * self.glen_a * SEC_IN_YEAR * 1e18
        sliding = self.cfg.processes.iceflow.physics.sliding
        tau_ref = SLIDINGCO * sliding.u_ref ** (1.0 / sliding.exponent)
        state.tau_ref = tf.ones_like(state.thk) * tau_ref
        state.dX = tf.ones_like(state.thk) * self.dx

        if x is None:
            x = np.arange(self.nx) * self.dx
        if y is None:
            y = np.arange(self.ny) * self.dy
        state.x = tf.constant(x, dtype=tf.float32)
        state.y = tf.constant(y, dtype=tf.float32)

        state.it = -1
        return state

    def step(self, dt: float) -> float:
        """Advance one step of at most dt (s); return the time step used (s)."""
        state = self.state
        state.thk.assign(self.ice_thick.astype(np.float32))
        state.usurf.assign(self.surface_h.astype(np.float32))
        iceflow.update(self.cfg, state)
        state.it += 1

        # IGM velocities are in m/yr, OGGM times in s
        divflux = (
            compute_divflux(state.ubar, state.vbar, state.thk, state.dX, state.dX)
            / SEC_IN_YEAR
        )
        speed = tf.abs(tf.stack([state.ubar, state.vbar]))
        speed_max = tf.reduce_max(speed).numpy() / SEC_IN_YEAR

        # Explicit thickness update, within the CFL condition
        if speed_max > 0:
            dt_cfl = min(self.cfl * self.dx / speed_max, self.max_dt)
        else:
            dt_cfl = self.max_dt
        dt_use = float(utils.clip_scalar(min(dt_cfl, dt), 0, self.max_dt))

        state.smb.assign(self.get_mb().astype(np.float32))
        state.thk.assign(tf.maximum(state.thk + dt_use * (state.smb - divflux), 0))
        self.ice_thick = state.thk.numpy().astype(np.float64)

        self.t += dt_use
        return dt_use
