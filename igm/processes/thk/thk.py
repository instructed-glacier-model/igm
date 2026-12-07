#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Evolve ice thickness and the ice surfaces by mass conservation.

Thickness transport and calving-front tracking are separate extension points,
each resolved by its own package (``transport.get_transport``,
``fronts.get_front``, ``domains.get_domain_constraints``). This module selects
them once, checks that the combination can actually run, and stores the result
on ``state.thk_components`` for the update to use.

A front declares how it composes with transport through its ``UPDATE_MODE``.
``replace_transport`` means it owns mass transport itself (both calving-front
methods do, through the explicit scheme's divergence), making that
non-composability explicit instead of silently ignoring the selected
transport scheme; ``after_transport`` means it runs right after the
transport step.

Before transport, ``thk_prev``, ``thk_active_mask_prev`` and ``mass_balance``
retain its inputs on state. All transport backends use ``mass_balance``.
"""

from dataclasses import dataclass, field
from types import ModuleType

import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State

from . import boundary
from .domains import (
    get_domain_constraints,
    initialize_active_domain,
    update_active_domain,
)
from .fronts import get_front
from .fronts.common import DIAGNOSTICS
from .rigid_body import remove_rigid_body_modes
from .sources import mass_balance
from .surfaces import get_density_ratio, update_surfaces, validate_density_ratio
from .transport import get_transport


@dataclass
class ThkComponents:
    """Run-level orchestration data for thickness evolution.

    Spatial fields and published diagnostics stay directly on ``state`` so
    IGM's generic state utilities can see them. Small non-spatial bookkeeping
    owned by a backend belongs in the namespaced ``component_state`` mapping.
    """

    transport_name: str
    transport: object
    front_name: str | None
    front: object | None
    pipeline: tuple
    domain_constraints: tuple
    boundaries: boundary.BoundaryConditions
    remove_rigid_body_modes: bool
    rho_ratio: float
    basal_mass_balance: bool = False
    transport_options: dict = field(default_factory=dict)
    component_state: dict = field(default_factory=dict)


#: Fields owned by a calving front, removed when an input file brings them
#: into a run without one.
FRONT_FIELDS = ("psi", "front_initial_extent", "front_initial_psi") + DIAGNOSTICS


def _check_component(name: str, module: ModuleType, kind: str) -> None:
    """Reject a dispatch-table entry that cannot act as a component."""
    missing = [
        callback
        for callback in ("initialize", "update")
        if not callable(getattr(module, callback, None))
    ]
    if missing:
        raise TypeError(
            f"{kind} {name!r} is missing callable(s): {', '.join(missing)}."
        )


def _select_components(cfg: DictConfig) -> ThkComponents:
    """Resolve the configuration into a validated set of components.

    Selection, composition, and the checks are one step because they depend on
    each other: the front is only compatible with certain transport schemes,
    and which component ends up owning mass transport decides which one has to
    support active domains.
    """

    # Select
    transport_name, transport = get_transport(cfg)
    front_name, front = get_front(cfg, transport_name)
    constraints = get_domain_constraints(cfg)

    _check_component(transport_name, transport, "Thickness transport")
    if front is not None:
        _check_component(front_name, front, "Front method")

    # Compose: a "replace_transport" front owns mass transport itself, so the
    # selected transport scheme does not run at all; an "after_transport"
    # front instead runs right after it.
    replaces_transport = front is not None and front.UPDATE_MODE == "replace_transport"
    mass_transport_name = front_name if replaces_transport else transport_name
    mass_transport = front if replaces_transport else transport
    pipeline = (
        (front,)
        if replaces_transport
        else ((transport,) if front is None else (transport, front))
    )

    # Check the combination
    boundaries = boundary.get_boundary_conditions(cfg)
    boundary.validate_backend(boundaries, transport, transport_name)
    if front is not None:
        boundary.validate_backend(boundaries, front, front_name)
    if constraints and not getattr(mass_transport, "SUPPORTS_ACTIVE_DOMAIN", False):
        raise ValueError(
            f"Thickness backend {mass_transport_name!r} does not support "
            "active-domain constraints."
        )
    smooth_sigma = float(getattr(cfg.processes.thk, "divflux_smooth_sigma", 0.0))
    if smooth_sigma != 0.0 and not getattr(
        mass_transport, "SUPPORTS_DIVFLUX_SMOOTHING", False
    ):
        raise ValueError(
            f"Thickness backend {mass_transport_name!r} cannot apply "
            "cfg.processes.thk.divflux_smooth_sigma, which is "
            "available only with scheme: explicit."
        )

    # Unanchored floating ice (icebergs) may be calved off after each update;
    # use the same canonical flotation ratio as the surface reconstruction.
    remove_rigid_body_modes = bool(
        getattr(cfg.processes.thk, "remove_rigid_body_modes", False)
    )
    rho_ratio = 1.0 / get_density_ratio(cfg)

    return ThkComponents(
        transport_name=transport_name,
        transport=transport,
        front_name=front_name,
        front=front,
        pipeline=pipeline,
        domain_constraints=constraints,
        boundaries=boundaries,
        remove_rigid_body_modes=remove_rigid_body_modes,
        rho_ratio=rho_ratio,
        basal_mass_balance="bmb" in cfg.processes,
    )


def _drop_front_fields(state: State) -> None:
    """Without a front, merge a loaded ``Href`` into ``thk`` and drop the rest."""
    if hasattr(state, "Href"):
        state.thk = state.thk + tf.cast(state.Href, state.thk.dtype)
        del state.Href
    for name in FRONT_FIELDS:
        if hasattr(state, name):
            delattr(state, name)


def initialize(cfg: DictConfig, state: State) -> None:
    # Check required fields
    if not hasattr(state, "topg"):
        raise ValueError(
            "The 'thk' module requires an initial topography ('state.topg')."
        )
    if not hasattr(state, "water_level"):
        raise ValueError(
            "The 'thk' module requires a water level ('state.water_level')."
        )

    # Select and validate components
    validate_density_ratio(cfg)
    components = _select_components(cfg)

    # Initialize state fields
    state.thk_components = components
    state.thk_prev = None
    state.mass_balance = None
    state.thk_active_mask_prev = None
    if components.front is None:
        _drop_front_fields(state)

    # Initialize components with current geometry
    update_surfaces(cfg, state)
    for component in components.pipeline:
        component.initialize(cfg, state)

    # Initialize active domain
    initialize_active_domain(cfg, state, components.domain_constraints)

    # Remove rigid-body modes
    if components.remove_rigid_body_modes:
        remove_rigid_body_modes(
            state, components.rho_ratio, components.front is not None
        )

    # Update surfaces
    update_surfaces(cfg, state)


def update(cfg: DictConfig, state: State) -> None:
    # Skip initialization iterations
    if state.it < 0:
        return

    # Log without synchronizing tensors
    if hasattr(state, "logger"):
        state.logger.info("Ice thickness equation")

    # Update active domain before transport
    components = state.thk_components
    if components.domain_constraints:
        update_active_domain(cfg, state, components.domain_constraints)

    # Save transport inputs
    state.thk_prev = state.thk
    state.thk_active_mask_prev = getattr(state, "thk_active_mask", None)
    state.mass_balance = tf.cast(mass_balance(state), state.thk.dtype)

    # Update components
    for component in components.pipeline:
        component.update(cfg, state)

    # Update active domain after transport
    if components.domain_constraints:
        update_active_domain(cfg, state, components.domain_constraints)

    # Remove rigid-body modes
    if components.remove_rigid_body_modes:
        front = components.front is not None
        removed = remove_rigid_body_modes(state, components.rho_ratio, front)
        if front:
            state.calved_thk = state.calved_thk + removed

    # Update surfaces
    update_surfaces(cfg, state)


def finalize(cfg: DictConfig, state: State) -> None:
    """Run the optional finalize callback of each selected component."""
    components = state.thk_components
    for component in reversed(components.pipeline):
        callback = getattr(component, "finalize", None)
        if callable(callback):
            callback(cfg, state)
