"""Tests for saving the network of a run as an emulator artifact."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from omegaconf import DictConfig, OmegaConf

import igm
from igm.common import State
from igm.common.runner.configuration.loader import load_yaml_recursive
from igm.processes.iceflow.mappings.interfaces.network import InterfaceNetwork
from igm.processes.iceflow.networks.artifacts import (
    check_network_export,
    export_network,
    load_emulator_artifact,
)

INPUTS = ["thk", "usurf", "arrhenius", "tau_ref", "dX"]
GPU_ONLY = pytest.mark.skipif(
    not tf.config.list_physical_devices("GPU"),
    reason="the Fourier layers run channels-first convolutions, on GPU only",
)
PRETRAINED_SETTINGS = {
    "numerics": {"Nz": 2, "basis_vertical": "molho", "basis_horizontal": "q1"},
    "physics": {"sliding": {"u_ref": 100.0}},
}


def make_cfg(iceflow: dict) -> DictConfig:
    cfg = load_yaml_recursive(
        Path(igm.__path__[0]) / "conf", exclude=["assimilations/pretraining"]
    )
    return OmegaConf.merge(
        cfg,
        {"processes": {"iceflow": {"inputs": INPUTS}}},
        {"processes": {"iceflow": iceflow}},
    )


def make_network(cfg: DictConfig) -> tf.keras.Model:
    state = State()
    state.thk = tf.zeros((32, 32))
    InterfaceNetwork.get_mapping_args(cfg, state)
    return state.iceflow_model


def make_inputs() -> tf.Tensor:
    rng = np.random.default_rng(0)
    thk = rng.uniform(0.0, 400.0, (32, 32))
    fields = [
        thk,
        2000.0 + thk + rng.uniform(0.0, 50.0, (32, 32)),
        np.full((32, 32), 78.0),
        rng.uniform(0.05, 0.3, (32, 32)),
        np.full((32, 32), 100.0),
    ]
    return tf.constant(np.stack(fields, axis=-1)[None], dtype=tf.float32)


def assert_same_velocity(actual: np.ndarray, expected: np.ndarray) -> None:
    scale = float(np.max(np.abs(expected)))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5 * scale)


@pytest.mark.unit
@pytest.mark.parametrize(
    "architecture",
    [
        "cnn",
        "dahunet",
        pytest.param("fno", marks=GPU_ONLY),
        pytest.param("hybrid_dahunet_fno", marks=GPU_ONLY),
    ],
)
@pytest.mark.parametrize("method", ["fixed", "adaptive", "none"])
def test_saved_network_gives_the_same_velocity(
    tmp_path: Path, architecture: str, method: str
) -> None:
    cfg = make_cfg(
        {"network": {"architecture": architecture}, "normalization": {"method": method}}
    )
    network = make_network(cfg)
    x = make_inputs()
    if method == "adaptive":
        network.input_normalizer.set_stats(
            tf.reduce_mean(x, axis=[0, 1, 2]),
            tf.math.reduce_variance(x, axis=[0, 1, 2]),
        )
    expected = network(x).numpy()

    path = export_network(network, cfg, tmp_path / "emulator_init.keras")

    np.testing.assert_array_equal(network(x).numpy(), expected)
    loaded = load_emulator_artifact(path, cfg, INPUTS)
    assert_same_velocity(loaded(x).numpy(), expected)


@pytest.mark.unit
def test_saved_pretrained_network_gives_the_same_velocity(tmp_path: Path) -> None:
    cfg = make_cfg(
        {
            **PRETRAINED_SETTINGS,
            "network": {"pretrained": True, "pretrained_path": "dahunet_micro.keras"},
        }
    )
    network = make_network(cfg)
    x = make_inputs()
    expected = network(x).numpy()

    path = export_network(network, cfg, tmp_path / "emulator_final.keras")

    assert_same_velocity(load_emulator_artifact(path, cfg, INPUTS)(x).numpy(), expected)


@pytest.mark.unit
def test_input_dependent_normalization_cannot_be_saved() -> None:
    network = make_network(make_cfg({"normalization": {"method": "automatic"}}))
    with pytest.raises(ValueError, match="normalization.method"):
        check_network_export(network)


@pytest.mark.unit
def test_relative_path_is_found_from_the_launch_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = make_cfg({})
    network = make_network(cfg)
    network(make_inputs())
    export_network(network, cfg, tmp_path / "run" / "emulator_init.keras")
    (tmp_path / "other").mkdir()
    monkeypatch.chdir(tmp_path / "other")

    load_emulator_artifact("run/emulator_init.keras", cfg, INPUTS, base_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="looked for"):
        load_emulator_artifact("run/missing.keras", cfg, INPUTS, base_dir=tmp_path)


def make_glacier() -> State:
    state = State()
    ny, nx = 40, 30
    x = np.arange(nx)[None, :] * 100.0
    y = np.arange(ny)[:, None] * 100.0
    r2 = ((x - 1500.0) / 1200.0) ** 2 + ((y - 2000.0) / 1600.0) ** 2
    thk = np.broadcast_to(np.maximum(0.0, 300.0 * (1.0 - r2)), (ny, nx))
    bed = 2000.0 - 0.1 * x
    state.thk = tf.Variable(thk, dtype=tf.float32)
    state.usurf = tf.Variable(bed + thk, dtype=tf.float32)
    state.dX = tf.Variable(tf.ones((ny, nx)) * 100.0)
    state.it = -1
    return state


@pytest.mark.integration
def test_run_restarts_from_its_saved_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = make_cfg({"nbit_init": 20, "network": {"save_model": True}})
    state = make_glacier()
    igm.processes.iceflow.initialize(cfg, state)
    expected = state.U.numpy()
    igm.processes.iceflow.update(cfg, state)
    igm.processes.iceflow.finalize(cfg, state)
    assert (tmp_path / "emulator_init.keras").exists()
    assert (tmp_path / "emulator_final.keras").exists()

    cfg = make_cfg(
        {
            "nbit_init": 0,
            "network": {
                "pretrained": True,
                "pretrained_path": str(tmp_path / "emulator_init.keras"),
            },
        }
    )
    state = make_glacier()
    igm.processes.iceflow.initialize(cfg, state)

    assert_same_velocity(state.U.numpy(), expected)
