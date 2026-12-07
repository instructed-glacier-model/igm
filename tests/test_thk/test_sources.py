#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""The thickness source term smb + bmb is shared by every transport scheme."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow as tf
from omegaconf import OmegaConf

import igm
from igm.processes.thk import thk as thk_module
from igm.processes.thk.masks import WATER_LEVEL_NO_OCEAN
from igm.processes.thk.sources import mass_balance

SCHEMES = ("explicit", "implicit", "implicit_x", "adi", "ffsl")
BACKENDS = SCHEMES + ("sub_grid", "level_set")


def _cfg(scheme, bmb_process=True):
    defaults = Path(igm.__file__).parent / "conf" / "processes" / "thk.yaml"
    cfg = OmegaConf.create({"processes": OmegaConf.load(defaults)})
    if scheme in ("sub_grid", "level_set"):
        cfg.processes.thk.front.method = scheme
    else:
        cfg.processes.thk.scheme = scheme
    if bmb_process:
        cfg.processes.bmb = {}
    return cfg


def _state(thk=100.0, smb=0.5, bmb=None, shape=(6, 9)):
    thickness = tf.fill(shape, tf.constant(thk, tf.float32))
    state = SimpleNamespace(
        thk=thickness,
        topg=tf.zeros_like(thickness),
        water_level=tf.constant(WATER_LEVEL_NO_OCEAN),
        ubar=tf.zeros_like(thickness),
        vbar=tf.zeros_like(thickness),
        smb=tf.fill(shape, tf.constant(smb, tf.float32)),
        dx=tf.constant(100.0),
        dt=tf.constant(1.0),
        it=0,
    )
    if bmb is not None:
        state.bmb = tf.fill(shape, tf.constant(bmb, tf.float32))
    return state


def _step(scheme, state, bmb_process=True):
    cfg = _cfg(scheme, bmb_process)
    thk_module.initialize(cfg, state)
    thk_module.update(cfg, state)
    return state


@pytest.mark.fast
@pytest.mark.unit
def test_mass_balance_is_smb_itself_without_bmb():
    state = _state()
    assert mass_balance(state) is state.smb

    del state.smb
    source = mass_balance(state)
    assert source is state.smb
    np.testing.assert_array_equal(source.numpy(), 0.0)


@pytest.mark.fast
@pytest.mark.unit
@pytest.mark.parametrize("scheme", BACKENDS)
def test_bmb_counts_only_with_the_bmb_process(scheme):
    """A bmb field read from an input file (e.g. an IGM output) is ignored."""
    with_process = _step(scheme, _state(thk=100.0, smb=0.5, bmb=-2.0))
    np.testing.assert_allclose(mass_balance(with_process).numpy(), -1.5)
    without = _step(scheme, _state(thk=100.0, smb=0.5, bmb=-2.0), bmb_process=False)
    np.testing.assert_allclose(without.thk.numpy(), 100.5, rtol=1e-6)


@pytest.mark.fast
@pytest.mark.unit
@pytest.mark.parametrize("scheme", BACKENDS)
def test_zero_bmb_is_bit_identical(scheme):
    without = _step(scheme, _state())
    with_zero = _step(scheme, _state(bmb=0.0))
    np.testing.assert_array_equal(with_zero.thk.numpy(), without.thk.numpy())


@pytest.mark.fast
@pytest.mark.unit
@pytest.mark.parametrize("scheme", BACKENDS)
def test_bmb_changes_thickness_like_smb(scheme):
    state = _step(scheme, _state(thk=100.0, smb=0.5, bmb=-2.0))
    np.testing.assert_allclose(state.thk.numpy(), 98.5, rtol=1e-6)
    np.testing.assert_allclose(state.divflux.numpy(), 0.0, atol=1e-4)


@pytest.mark.fast
@pytest.mark.unit
@pytest.mark.parametrize("scheme", BACKENDS)
def test_melt_beyond_the_available_ice_is_clipped(scheme):
    state = _step(scheme, _state(thk=1.0, smb=0.0, bmb=-5.0))
    np.testing.assert_array_equal(state.thk.numpy(), 0.0)


@pytest.mark.parametrize("scheme", BACKENDS)
def test_transport_receives_the_saved_source_once_per_step(scheme, monkeypatch):
    cfg = _cfg(scheme)
    state = _state(bmb=-0.2)
    thk_module.initialize(cfg, state)
    backend = state.thk_components.pipeline[0]
    original_update = backend.update
    sources = []

    def calculate_source(state):
        source = mass_balance(state)
        sources.append(source)
        return source

    def update(cfg, state):
        source = state.mass_balance
        np.testing.assert_array_equal(source, sources[-1])
        # A later forcing change must not alter the source supplied to transport.
        state.smb = state.smb + 1.0
        original_update(cfg, state)
        assert state.mass_balance is source

    monkeypatch.setattr(thk_module, "mass_balance", calculate_source)
    monkeypatch.setattr(backend, "update", update)
    for iteration in range(2):
        previous = state.thk.numpy()
        thk_module.update(cfg, state)
        assert len(sources) == iteration + 1
        source = state.mass_balance
        np.testing.assert_array_equal(state.thk_prev, previous)
        assert state.thk_active_mask_prev is None
        np.testing.assert_allclose(state.thk, previous + source, rtol=1e-6)
        # Queries see current forcing without replacing the saved input.
        np.testing.assert_allclose(mass_balance(state), source + 1.0)
        assert state.mass_balance is source
        np.testing.assert_array_equal(state.mass_balance, sources[-1])


@pytest.mark.parametrize("scheme", BACKENDS)
@pytest.mark.parametrize("forcing_dtype", [tf.float32, tf.float64])
def test_source_is_snapshotted_in_the_transport_dtype(scheme, forcing_dtype):
    cfg = _cfg(scheme, bmb_process=False)
    state = _state()
    state.smb = tf.fill(state.thk.shape, tf.constant(0.123456789012, forcing_dtype))
    thk_module.initialize(cfg, state)
    thk_module.update(cfg, state)
    source = state.mass_balance
    assert isinstance(source, tf.Tensor)
    assert source.dtype == state.thk.dtype
    assert mass_balance(state).dtype == forcing_dtype
    state.smb = state.smb + 1.0
    np.testing.assert_array_equal(
        source, np.full(source.shape, np.float32(0.123456789012))
    )
    np.testing.assert_allclose(state.thk, 100.0 + source, rtol=1e-6)


@pytest.mark.parametrize("scheme", BACKENDS)
def test_missing_smb_records_a_zero_source(scheme):
    cfg = _cfg(scheme, bmb_process=False)
    state = _state()
    del state.smb
    previous = state.thk.numpy()
    thk_module.initialize(cfg, state)
    thk_module.update(cfg, state)
    np.testing.assert_array_equal(state.mass_balance, 0.0)
    np.testing.assert_array_equal(state.thk, previous)


def test_initialization_discards_stale_transport_inputs():
    cfg = _cfg("explicit")
    state = _state()
    state.thk_prev = state.thk
    state.mass_balance = state.smb
    state.thk_active_mask_prev = tf.ones_like(state.thk, tf.bool)
    thk_module.initialize(cfg, state)
    assert state.thk_prev is None
    assert state.mass_balance is None
    assert state.thk_active_mask_prev is None


def test_previous_geometry_and_active_mask_are_immutable():
    cfg = _cfg("explicit")
    cfg.processes.thk.domain.constraints = [{"method": "state_mask", "field": "active"}]
    state = _state()
    state.active = tf.Variable(tf.ones_like(state.thk, tf.bool))
    thk_module.initialize(cfg, state)
    assert isinstance(state.thk, tf.Tensor)
    assert isinstance(state.thk_active_mask, tf.Tensor)
    thk_module.update(cfg, state)
    state.thk = state.thk + 1.0
    state.active.assign(tf.zeros_like(state.active))
    thk_module.update_active_domain(cfg, state, state.thk_components.domain_constraints)
    np.testing.assert_array_equal(state.thk_prev, 100.0)
    np.testing.assert_array_equal(state.thk_active_mask_prev, True)
    np.testing.assert_array_equal(state.thk_active_mask, False)
