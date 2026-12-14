#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State
from igm.utils.math.tridiagonal import solve_tridiagonal_thomas

from ...dissipation import compute_dissipation
from ...shelf import compute_shelf
from ...surface import compute_surface
from ...temperature import compute_pmp
from ...utils.fields import reset_ice_free_enthalpy
from ..drainage import update_drainage
from .utils.assembly import assemble_system
from .utils.bc import compute_bc
from .utils.diffusivity import compute_diffusivity
from .utils.melt import compute_basal_melt_rate


def update_vertical(
    cfg: DictConfig,
    state: State,
    dt: tf.Tensor,
    w: tf.Tensor,
    margin: tf.Tensor,
) -> None:
    """
    Update the vertical part of the enthalpy over the time dt.

    Computes the heat sources and boundary conditions, then performs the
    vertical advection-diffusion (implicit), the water drainage and the column
    bounds. Horizontal advection is applied separately, at every time step.

    Args:
        dt: Time since the last vertical update (yr).
        w: Velocity relative to the thermal levels (m yr^-1).
        margin: Columns without advection or strain heating.

    Updates state.E (J kg^-1) and state.basal_melt_rate (m ice yr^-1), which
    is 0 in contact with the ocean (the water drained there is discarded).
    """
    # (i) SOURCE & BOUNDARY TERMS

    # Surface enthalpy BC from air temperature
    E_s, _ = compute_surface(cfg, state)

    # Pressure melting point enthalpy
    E_pmp, T_pmp = compute_pmp(cfg, state)

    # Columns in contact with the ocean and their basal enthalpy
    ocean, E_shelf = compute_shelf(cfg, state, T_pmp)

    # Volumetric strain heating and basal frictional heating
    strain_heat, friction_heat = compute_dissipation(cfg, state)

    # (ii) SOLVE FOR ENTHALPY (state.E, state.basal_melt_rate)

    # Vertical advection-diffusion (implicit)
    solve_vertical(
        cfg,
        state,
        dt,
        strain_heat,
        friction_heat,
        E_pmp,
        E_s,
        ocean,
        E_shelf,
        w,
        margin,
    )

    # Drainage
    update_drainage(cfg, state, dt, E_pmp)

    # Prevent refreezing if needed
    allow_basal_refreezing = cfg.processes.enthalpy.solver.allow_basal_refreezing
    if not allow_basal_refreezing:
        state.basal_melt_rate = tf.maximum(state.basal_melt_rate, 0.0)

    # Reset ice-free columns to the bounded surface enthalpy for future advance
    ice_free = state.thk <= 0.0
    reset_ice_free_enthalpy(cfg, state, E_s, ice_free)

    # Floating melt comes from bmb; an ice-free column has no basal melt.
    state.basal_melt_rate = tf.where(ocean | ice_free, 0.0, state.basal_melt_rate)


def solve_vertical(
    cfg: DictConfig,
    state: State,
    dt: tf.Tensor,
    strain_heat: tf.Tensor,
    friction_heat: tf.Tensor,
    E_pmp: tf.Tensor,
    E_s: tf.Tensor,
    ocean: tf.Tensor,
    E_shelf: tf.Tensor,
    w: tf.Tensor,
    margin: tf.Tensor,
) -> None:
    """
    Solve the vertical advection-diffusion of the enthalpy over the time dt.

    Solves the 1D vertical enthalpy equation implicitly using a finite difference
    scheme with upwind advection. Handles boundary conditions at the surface and
    base, enforces enthalpy bounds, and computes the basal melt rate.

    Args:
        dt: Time step (yr).
        strain_heat: Volumetric strain heating rate (W m^-3).
        friction_heat: Areal frictional heating rate at the bed (W m^-2).
        E_pmp: Pressure melting point enthalpy (J kg^-1).
        E_s: Surface enthalpy boundary condition (J kg^-1).
        ocean: Columns in contact with the ocean (floating ice, ice-free ocean).
        E_shelf: Dirichlet value of their basal enthalpy (J kg^-1).
        w: Velocity relative to the thermal levels (m yr^-1).
        margin: Columns without advection or strain heating.

    The caller supplies w and margin from the geometry update.

    Updates state.E (J kg^-1) and state.basal_melt_rate (m ice yr^-1).
    """
    cfg_thermal = cfg.processes.enthalpy.thermal
    cfg_physics = cfg.processes.iceflow.physics
    cfg_solver = cfg.processes.enthalpy.solver

    rho_ice = cfg_physics.ice_density
    dz_min = cfg_physics.thr_ice_thk

    k_ice = cfg_thermal.k_ice
    c_ice = cfg_thermal.c_ice
    L_ice = cfg_thermal.L_ice
    T_ref = cfg_thermal.T_ref
    T_min = cfg_thermal.T_min
    K_ratio = cfg_thermal.K_ratio
    override_basal_at_pmp = cfg_solver.override_basal_at_pmp

    dzeta = state.iceflow.discr_v.enthalpy.dzeta
    dz = dzeta * state.thk[None, ...]

    # Thermal diffusivity
    K = compute_diffusivity(state.E, E_pmp, k_ice, rho_ice, c_ice, K_ratio)

    # Apply strain heating outside the thermal margin
    f = tf.where(margin, 0.0, strain_heat / rho_ice)

    # Boundary conditions: no geothermal or frictional heat under floating ice
    q_basal = tf.where(ocean, 0.0, state.basal_heat_flux + friction_heat)
    dEdz_dry = -(c_ice / k_ice) * q_basal

    # With the bedrock_temperature module (implicit coupling), the heat flux from the
    # bedrock decreases linearly with the temperature T_b at the ice base,
    #   q = basal_heat_flux - conductance * (T_b - T_b_ref),
    # which makes the cold and dry basal condition a Robin condition.
    conductance = getattr(state, "basal_heat_flux_conductance", None)
    dVB_dE = None
    if conductance is not None:
        conductance = tf.where(ocean, 0.0, conductance)
        E_b_ref = c_ice * (state.basal_heat_flux_T_ref - T_ref)
        dEdz_dry = dEdz_dry - conductance * E_b_ref / k_ice
        dVB_dE = tf.where(state.h_water_till <= 0.0, conductance / k_ice, 0.0)

    BCB, VB, VS = compute_bc(state.E, E_pmp, E_s, state.h_water_till, dEdz_dry)

    if override_basal_at_pmp:
        BCB = tf.zeros_like(E_s)
        VB = E_pmp[0]
        VS = E_s

    # Dirichlet at the base of the ice in contact with the ocean
    BCB = tf.where(ocean, 0.0, BCB)
    VB = tf.where(ocean, E_shelf, VB)

    # Assemble system
    spy = 31556926.0
    L, M, U, R = assemble_system(
        state.E,
        dt * spy,
        tf.maximum(dz, dz_min),
        w / spy,
        K,
        f,
        BCB,
        VB,
        VS,
        dVB_dE,
    )

    # Solve system
    state.E = solve_tridiagonal_thomas(L, M, U, R)

    # Clamp basal enthalpy to E_pmp at dry-bed points to avoid spurious melt spikes
    E_base = tf.where(
        state.h_water_till <= 0.0, tf.minimum(state.E[0], E_pmp[0]), state.E[0]
    )
    state.E = tf.concat([E_base[None, ...], state.E[1:]], axis=0)

    # Enforce bounds
    E_min = c_ice * (T_min - T_ref)
    E_max = E_pmp + L_ice
    state.E = tf.clip_by_value(state.E, E_min, E_max)

    # Heat flux from the bedrock at the new basal temperature
    if conductance is not None:
        T_b = tf.minimum(state.E[0], E_pmp[0]) / c_ice + T_ref
        q_basal = q_basal - conductance * (T_b - state.basal_heat_flux_T_ref)

    # Compute basal melt rate
    state.basal_melt_rate = compute_basal_melt_rate(
        state.E,
        E_pmp,
        E_s,
        state.h_water_till,
        q_basal,
        k_ice,
        c_ice,
        K_ratio,
        rho_ice,
        L_ice,
        tf.maximum(dz[0], dz_min),
    )
