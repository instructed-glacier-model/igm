#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from igm.processes.thk import thk as thk_module
from igm.processes.thk.rigid_body import anchored_ice_mask, remove_rigid_body_modes

RHO_RATIO = 1028.0 / 918.0


def _geometry():
    """Build grounded, shelf, iceberg, hinged, and isolated test ice."""
    thk = np.zeros((9, 12), np.float32)
    topg = np.full((9, 12), -900.0, np.float32)  # deep water ...
    topg[:, :2] = 100.0  # ... but a grounded strip on the left
    thk[1:6, 0:5] = 500.0  # grounded ice (cols 0-1) + attached shelf (cols 2-4)
    thk[1:3, 7:9] = 200.0  # iceberg: no grounded node in its component
    # Hinged piece: its only shelf contact is the (5, 4)-(6, 5) diagonal.
    thk[6:8, 5:7] = 200.0
    topg[8, 10] = 100.0
    thk[8, 10] = 50.0  # isolated grounded node
    return thk, topg


def test_anchored_mask_keeps_grounded_ice_and_attached_shelf_only():
    thk, topg = _geometry()
    ice = thk > 0
    grounded = ice & (thk + RHO_RATIO * topg > 0)
    keep = anchored_ice_mask(tf.constant(ice), tf.constant(grounded)).numpy()
    assert keep[1:6, 0:5].all()  # grounded strip and its shelf
    assert not keep[1:3, 7:9].any()  # iceberg removed
    # A node-only hinge carries no membrane stress and must not anchor the piece.
    assert not keep[6:8, 5:7].any()
    assert keep[8, 10]  # an isolated grounded node stays


def test_anchored_mask_does_not_propagate_along_a_diagonal_node_chain():
    ice = np.eye(7, dtype=bool)
    grounded = np.zeros_like(ice)
    grounded[0, 0] = True

    keep = anchored_ice_mask(tf.constant(ice), tf.constant(grounded)).numpy()

    assert keep[0, 0]
    assert not keep[1:, 1:].any()


def test_anchored_mask_drops_a_floating_line_without_active_cells():
    ice = np.zeros((5, 8), dtype=bool)
    ice[2, 1:7] = True
    grounded = np.zeros_like(ice)
    grounded[2, 1] = True

    keep = anchored_ice_mask(tf.constant(ice), tf.constant(grounded)).numpy()

    assert keep[2, 1]
    assert not keep[2, 2:].any()


def test_anchored_mask_reaches_the_end_of_a_winding_shelf():
    # This one-cell-wide path in cell space has graph distance greater than
    # either grid dimension, so max(Ny, Nx) flood-fill iterations truncate it.
    cells = np.zeros((9, 9), dtype=bool)
    for row in range(0, 9, 2):
        cells[row, :] = True
        if row + 1 < 9:
            cells[row + 1, 8 if (row // 2) % 2 == 0 else 0] = True
    ice = np.zeros((10, 10), dtype=bool)
    for row, col in np.argwhere(cells):
        ice[row : row + 2, col : col + 2] = True
    grounded = np.zeros_like(ice)
    grounded[0, 0] = True

    keep = anchored_ice_mask(tf.constant(ice), tf.constant(grounded)).numpy()

    np.testing.assert_array_equal(keep, ice)


def test_remove_rigid_body_modes_touches_only_the_dropped_columns():
    thk, topg = _geometry()
    state = SimpleNamespace(
        thk=tf.constant(thk), topg=tf.constant(topg), water_level=tf.constant(0.0)
    )
    removed = remove_rigid_body_modes(state, RHO_RATIO).numpy()
    out = state.thk.numpy()
    assert not out[1:3, 7:9].any() and not out[6:8, 5:7].any()
    np.testing.assert_array_equal(out[1:6, 0:5], 500.0)  # anchored ice untouched
    assert out[8, 10] == 50.0  # grounded, however isolated, is never removed
    np.testing.assert_array_equal(removed, np.where(out != thk, thk, 0.0))


def test_with_a_front_filling_nodes_and_partial_cells_are_kept():
    thk, topg = _geometry()
    thk[3, 5] = 500.0  # a node that has just filled: no full Q1 cell yet
    href = np.zeros_like(thk)
    href[2, 5] = 100.0  # a partial cell next to the shelf
    href[1, 9] = 80.0  # a partial cell of the iceberg
    state = SimpleNamespace(
        thk=tf.constant(thk),
        Href=tf.constant(href),
        topg=tf.constant(topg),
        water_level=tf.constant(0.0),
    )
    removed = remove_rigid_body_modes(state, RHO_RATIO, front=True).numpy()
    out = state.thk.numpy()
    assert out[3, 5] == 500.0  # kept next to the anchored shelf
    assert state.Href.numpy()[2, 5] == 100.0
    assert not out[1:3, 7:9].any() and state.Href.numpy()[1, 9] == 0.0
    assert removed.sum() == np.float32(thk[1:3, 7:9].sum() + thk[6:8, 5:7].sum() + 80.0)


def test_thickness_update_runs_rigid_body_cleanup_only_when_enabled(monkeypatch):
    calls = []
    monkeypatch.setattr(
        thk_module,
        "remove_rigid_body_modes",
        lambda state, rho_ratio, front=False: calls.append(rho_ratio),
    )
    monkeypatch.setattr(thk_module, "update_surfaces", lambda cfg, state: None)
    cfg = SimpleNamespace(outputs=None)

    for enabled in (False, True):
        state = SimpleNamespace(
            it=0,
            thk=tf.zeros((2, 2)),
            thk_components=SimpleNamespace(
                domain_constraints=(),
                pipeline=(),
                front=None,
                basal_mass_balance=False,
                remove_rigid_body_modes=enabled,
                rho_ratio=RHO_RATIO,
            ),
        )
        thk_module.update(cfg, state)

    assert calls == [RHO_RATIO]


def test_front_allowance_removes_a_full_cell_attached_only_at_one_corner():
    import tensorflow as tf

    from igm.processes.thk.rigid_body import remove_rigid_body_modes

    h = np.zeros((7, 7), np.float64)
    bed = np.full_like(h, -300.0)
    h[1:4, 1:4] = 100.0
    bed[1:4, 1] = 0.0
    h[3:5, 3:5] = 100.0  # shares only the floating anchor node (3,3)
    h[6, 6], bed[6, 6] = 10.0, 0.0  # isolated grounded ice stays
    state = SimpleNamespace(
        thk=tf.constant(h),
        topg=tf.constant(bed),
        water_level=tf.zeros_like(tf.constant(h)),
        Href=tf.zeros_like(tf.constant(h)),
    )
    removed = remove_rigid_body_modes(state, 918 / 1028, front=True).numpy()
    assert state.thk.numpy()[3, 3] == 100.0
    assert (
        state.thk.numpy()[3, 4]
        == state.thk.numpy()[4, 3]
        == state.thk.numpy()[4, 4]
        == 0.0
    )
    np.testing.assert_array_equal(state.thk.numpy()[1:4, 1:4], h[1:4, 1:4])
    assert state.thk.numpy()[6, 6] == 10.0
    assert removed.sum() == 300.0


def test_front_allowance_keeps_a_new_filling_node_and_adjacent_reservoir():
    import tensorflow as tf

    from igm.processes.thk.rigid_body import remove_rigid_body_modes

    h = np.zeros((7, 7), np.float64)
    bed = np.full_like(h, -300.0)
    h[1:4, 1:4] = 100.0
    bed[1:4, 1] = 0.0
    h[2, 4] = 50.0  # no full cell yet, attached along the front
    href = np.zeros_like(h)
    href[1, 4], href[6, 0] = 20.0, 30.0
    state = SimpleNamespace(
        thk=tf.constant(h),
        topg=tf.constant(bed),
        water_level=tf.zeros_like(tf.constant(h)),
        Href=tf.constant(href),
    )
    removed = remove_rigid_body_modes(state, 918 / 1028, front=True).numpy()
    assert state.thk.numpy()[2, 4] == 50.0
    assert state.Href.numpy()[1, 4] == 20.0
    assert state.Href.numpy()[6, 0] == 0.0
    assert removed.sum() == 30.0
