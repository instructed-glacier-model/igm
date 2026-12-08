#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Transport relative to fixed or evolving thermal levels.

Thickness retains only the inputs of its mass-transport step. Thermal masks,
source routing and relative velocity are computed here, once per thermal step.
Thermal fluxes always use first-order upwind, independently of thickness transport.
Geometry changes outside mass transport do not receive a separate remapping.
"""

import math
from types import SimpleNamespace
from typing import Optional, Tuple

import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State
from igm.processes.iceflow.discretization.vertical.utils import apply_vertical_map
from igm.processes.thk.boundary import BoundaryConditions
from igm.processes.thk.domains import face_masks

from .utils.masks import enthalpy_margin_mask
from .velocity import layer_flux_divergence, thermal_velocity


def initialize_enthalpy_geometry(cfg: DictConfig, state: State) -> None:
    """Cache transport options and inflow profiles from this initialization.

    Restart edges supply new inflow profiles; earlier profiles are not persisted.
    """
    # Check thermal margin thickness
    cfg_solver = cfg.processes.enthalpy.solver
    margin_limit = float(cfg_solver.margin_ice_thickness_limit)
    if not math.isfinite(margin_limit) or margin_limit <= 0.0:
        raise ValueError(
            "enthalpy.solver.margin_ice_thickness_limit must be finite and positive."
        )

    # Start with fixed-geometry boundaries and source settings
    evolving = "thk" in cfg.processes
    thk_options = {}
    boundaries = BoundaryConditions("zero", "zero", "zero", "zero")
    active_bmb = "bmb" in cfg.processes

    # Use the resolved thickness settings when geometry evolves
    if evolving:
        components = state.thk_components
        thk_options = components.transport_options
        boundaries = components.boundaries
        active_bmb = components.basal_mass_balance

    # Cache the settings shared by horizontal and vertical thermal transport
    thk_ghosts = tuple(
        thk_options.get(side + "_ghost") for side in ("left", "right", "top", "bottom")
    )
    options = dict(
        evolving=evolving,
        active_bmb=active_bmb,
        correct_w_for_melt=bool(cfg_solver.correct_w_for_melt),
        margin_limit=margin_limit,
        boundaries=boundaries,
        thk_ghosts=thk_ghosts,
    )

    # Save the initial enthalpy profiles at prescribed inflow boundaries
    E = state.E
    edges = (E[..., :1], E[..., -1:], E[..., :1, :], E[..., -1:, :])
    inflow = []
    for edge, mode in zip(edges, boundaries):
        if mode == "dirichlet":
            inflow.append(edge)
        else:
            inflow.append(None)
    state.enthalpy_geometry = SimpleNamespace(options=options, inflow=tuple(inflow))


def update_enthalpy_geometry(
    cfg: DictConfig, state: State
) -> Tuple[tf.Tensor, tf.Tensor, Optional[tf.Tensor], Optional[tf.Tensor]]:
    """Return relative w, thermal margin, and active x/y faces for this step.

    Evolving geometry uses the thickness, source and active mask recorded by
    transport. The melt correction uses the latest available BMB or thermal
    melt rate. Run BMB before thickness transport to use the same BMB in both.
    Fixed geometry ignores thickness-transport sources and stale components.
    """
    options = state.enthalpy_geometry.options

    # Start with a fixed grid: source=None selects the fixed-geometry velocity
    thk_prev = state.thk
    source = None
    active_mask = None

    # Use the actual transport inputs when thickness has evolved
    if options["evolving"]:
        if state.mass_balance is None or state.thk_prev is None:
            raise RuntimeError(
                "thk.update must run before enthalpy.update for evolving geometry."
            )
        thk_prev = state.thk_prev
        source = state.mass_balance
        active_mask = state.thk_active_mask_prev

    # Ignore basal mass-balance fields unless the BMB process is active
    bmb = None
    if options["active_bmb"] and hasattr(state, "bmb"):
        bmb = state.bmb

    # Compute the shared thermal velocity and masks in one graph
    discr = state.iceflow.discr_v.enthalpy
    return _update_enthalpy_geometry(
        discr.V_U_to_E_int,
        state.U,
        state.V,
        discr.zeta,
        state.thk,
        thk_prev,
        state.dx,
        source,
        active_mask,
        state.basal_melt_rate,
        bmb,
        options,
    )


@tf.function(autograph=False)
def _update_enthalpy_geometry(
    V_U_to_E_int: tf.Tensor,
    U: tf.Tensor,
    V: tf.Tensor,
    zeta: tf.Tensor,
    thk: tf.Tensor,
    thk_prev: tf.Tensor,
    dx: tf.Tensor,
    source: Optional[tf.Tensor],
    active_mask: Optional[tf.Tensor],
    basal_melt_rate: tf.Tensor,
    bmb: Optional[tf.Tensor],
    options: dict,
) -> Tuple[tf.Tensor, tf.Tensor, Optional[tf.Tensor], Optional[tf.Tensor]]:
    """Compute thermal transport from tensor inputs and cached settings."""
    boundaries = options["boundaries"]
    margin_limit = options["margin_limit"]
    thk_ghosts = options["thk_ghosts"]

    # Continue fixed geometry through open edges, as for horizontal enthalpy
    if source is None:
        thk_ghosts = (thk[:, :1], thk[:, -1:], thk[:1, :], thk[-1:, :])

    # Exclude thermal advection near the old and new ice margins
    margin = enthalpy_margin_mask(thk_prev, thk, margin_limit, boundaries)

    # Use the same active faces and geometry source as thickness transport
    x_mask = None
    y_mask = None
    if active_mask is not None:
        x_mask, y_mask = face_masks(
            active_mask,
            periodic_x=boundaries.left == "periodic",
            periodic_y=boundaries.top == "periodic",
        )
        source = tf.where(active_mask, source, 0.0)

    # Select basal melt advection, which also applies when thickness is fixed
    if not options["correct_w_for_melt"]:
        melt = tf.zeros_like(thk)
    elif bmb is not None:
        melt = -bmb
    else:
        melt = basal_melt_rate

    # Integrate horizontal velocity from the bed to each thermal level
    IU = apply_vertical_map(V_U_to_E_int, U)
    IV = apply_vertical_map(V_U_to_E_int, V)

    # Compute first-order upwind layer-flux divergences as one batch
    divQ = layer_flux_divergence(
        IU,
        IV,
        zeta,
        thk,
        dx,
        boundaries,
        x_mask,
        y_mask,
        thk_ghosts,
    )

    # Convert to velocity relative to the thermal grid and apply the margin mask
    w = thermal_velocity(divQ, zeta, source, melt)
    w = tf.where(margin, 0.0, w)
    return w, margin, x_mask, y_mask
