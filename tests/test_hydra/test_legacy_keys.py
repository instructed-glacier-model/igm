"""Tests of igm.common.legacy: legacy keys fail, deprecated ones are moved."""

import io
import sys

import pytest
from omegaconf import DictConfig, OmegaConf
from rich.console import Console

from igm import igm_run
from igm.common import legacy
from igm.common.legacy import (
    check_legacy_keys,
    upgrade_unified_config,
    upgrade_unified_overrides,
)


@pytest.mark.fast
@pytest.mark.unit
def test_passes_on_clean_config():
    cfg = OmegaConf.create(
        {
            "processes": {
                "iceflow": {
                    "physics": {
                        "sliding": {"tau_ref": 0.2154, "regularization": 1.0e-10},
                        "viscosity": {"arrhenius": 78.0, "exponent": 3.0},
                    }
                }
            }
        }
    )
    check_legacy_keys(cfg)  # no raise


@pytest.mark.fast
@pytest.mark.unit
@pytest.mark.parametrize(
    "legacy_path,value",
    [
        ("processes.iceflow.physics.init_slidingco", 0.0464),
        ("processes.iceflow.physics.init_tau_ref", 0.0464),
        ("processes.iceflow.physics.init_arrhenius", 78.0),
        ("processes.iceflow.physics.enhancement_factor", 1.0),
        ("processes.iceflow.physics.exp_glen", 3.0),
        ("processes.iceflow.physics.regu_glen", 1.0e-5),
    ],
)
def test_raises_on_legacy_flat_key(legacy_path, value):
    cfg = OmegaConf.create({})
    OmegaConf.update(cfg, legacy_path, value, force_add=True)
    with pytest.raises(ValueError, match="parameter names that have been renamed"):
        check_legacy_keys(cfg)


@pytest.mark.fast
@pytest.mark.unit
@pytest.mark.parametrize("law", ["weertman", "regu_coulomb", "budd", "mohr_coulomb"])
def test_raises_on_legacy_sliding_sub_block(law):
    cfg = OmegaConf.create({})
    OmegaConf.update(
        cfg,
        f"processes.iceflow.physics.sliding.{law}.exponent",
        3.0,
        force_add=True,
    )
    with pytest.raises(ValueError, match="parameter names that have been renamed"):
        check_legacy_keys(cfg)


@pytest.mark.fast
@pytest.mark.unit
def test_message_lists_all_offenders():
    cfg = OmegaConf.create({})
    OmegaConf.update(cfg, "processes.iceflow.physics.exp_glen", 3.0, force_add=True)
    OmegaConf.update(
        cfg, "processes.iceflow.physics.init_slidingco", 0.0464, force_add=True
    )
    with pytest.raises(ValueError) as excinfo:
        check_legacy_keys(cfg)
    msg = str(excinfo.value)
    assert "init_slidingco" in msg
    assert "exp_glen" in msg
    assert "transition guide" in msg


@pytest.mark.fast
@pytest.mark.unit
@pytest.mark.parametrize(
    "removed_path,value,listed",
    [
        ("processes.iceflow.emulator.lr", 1.0e-4, "processes.iceflow.emulator"),
        ("processes.iceflow.solver.nbitmax", 100, "processes.iceflow.solver"),
        ("processes.iceflow.diagnostic.save_freq", 1, "processes.iceflow.diagnostic"),
        (
            "processes.iceflow.physics.sliding.slidingco",
            0.0464,
            "processes.iceflow.physics.sliding.slidingco",
        ),
    ],
)
def test_raises_on_removed_key(removed_path, value, listed):
    cfg = OmegaConf.create({})
    OmegaConf.update(cfg, removed_path, value, force_add=True)
    with pytest.raises(ValueError, match="have been removed") as excinfo:
        check_legacy_keys(cfg)
    assert f"'{listed}'" in str(excinfo.value)


@pytest.fixture
def panels(monkeypatch) -> io.StringIO:
    """What the deprecation panels print."""
    printed = io.StringIO()
    monkeypatch.setattr(legacy, "_console", Console(file=printed, width=120))
    return printed


@pytest.mark.fast
@pytest.mark.unit
def test_unified_overrides_move_up_one_level(panels):
    args = [
        "igm_run",
        "+experiment=params",
        "processes.iceflow.unified.nbit=10",
        "+processes.iceflow.unified.network.params.extra=1",
        "++processes.iceflow.unified.adam.lr=1e-3",
        "~processes.iceflow.unified.bcs",
        "processes.iceflow.unified={retrain_freq:3}",
        "~processes.iceflow.unified",
        "processes.iceflow.method=unified",
        "processes.iceflow.numerics.Nz=4",
    ]
    assert upgrade_unified_overrides(args) == [
        "igm_run",
        "+experiment=params",
        "++processes.iceflow.nbit=10",
        "+processes.iceflow.network.params.extra=1",
        "++processes.iceflow.adam.lr=1e-3",
        "~processes.iceflow.bcs",
        "++processes.iceflow={retrain_freq:3}",
        "processes.iceflow.numerics.Nz=4",
    ]
    out = panels.getvalue()
    assert "deprecated parameters (command line)" in out
    assert "unified.nbit" in out
    assert "++nbit" not in out


@pytest.mark.fast
@pytest.mark.unit
def test_current_overrides_are_kept_silently(panels):
    args = ["igm_run", "processes.iceflow.nbit=10", "processes.time.end=5"]
    assert upgrade_unified_overrides(args) == args
    assert panels.getvalue() == ""


@pytest.mark.fast
@pytest.mark.unit
def test_removed_method_override_raises():
    with pytest.raises(ValueError, match="unified is the only ice-flow method"):
        upgrade_unified_overrides(["igm_run", "processes.iceflow.method=emulated"])


def _config(unified: dict, **iceflow) -> DictConfig:
    """A struct config with defaults, some new keys and an old unified block."""
    defaults = {"nbit": 5, "adam": {"lr": 5e-4, "lr_init": 2e-3}, "network": {}}
    cfg = OmegaConf.create(
        {"processes": {"iceflow": {**defaults, **iceflow, "unified": unified}}}
    )
    OmegaConf.set_struct(cfg, True)
    return cfg


@pytest.mark.fast
@pytest.mark.unit
def test_unified_block_moves_up_below_the_command_line(panels):
    cfg = _config(
        {"nbit": 7, "adam": {"lr": 1e-3}, "network": {"params": {"extra": 1}}},
        nbit=9,
    )
    upgrade_unified_config(
        cfg, ["processes.iceflow.adam.lr=5e-4", "processes.time.end=1"]
    )
    assert OmegaConf.to_container(cfg.processes.iceflow) == {
        "nbit": 7,
        "adam": {"lr": 5e-4, "lr_init": 2e-3},
        "network": {"params": {"extra": 1}},
    }
    out = panels.getvalue()
    assert "deprecated parameters (yaml)" in out
    assert "unified.adam.lr" in out


@pytest.mark.fast
@pytest.mark.unit
def test_dict_override_keeps_only_the_keys_it_sets(panels):
    cfg = _config({"adam": {"lr": 1e-3, "lr_init": 0.5}})
    # As Hydra composes processes.iceflow.adam={lr:0.1}
    cfg.processes.iceflow.adam.lr = 0.1
    upgrade_unified_config(cfg, ["processes.iceflow.adam={lr:0.1}"])
    assert OmegaConf.to_container(cfg.processes.iceflow.adam) == {
        "lr": 0.1,
        "lr_init": 0.5,
    }


@pytest.mark.fast
@pytest.mark.unit
@pytest.mark.parametrize(
    "unified, iceflow, overrides, expected",
    [
        ({"bcs": [1]}, {}, ["~processes.iceflow.bcs"], {"bcs": "absent"}),
        ({"adam": {"lr": 3e-3}}, {}, ["processes.iceflow.adam={}"], {"adam.lr": 3e-3}),
        (
            {"nbit": 7, "nbit_init": 1},
            {"nbit_init": "${processes.iceflow.nbit}"},
            ["processes.iceflow.nbit_init=${processes.iceflow.nbit}"],
            {"nbit_init": 7},
        ),
        ({"nbit": 10}, {}, ["processes.iceflow.unified.nbit=10"], {"nbit": 10}),
        ({"nbit": 7}, {"nbit": 10}, ["++processes.iceflow={nbit:10}"], {"nbit": 10}),
    ],
    ids=["delete", "empty_dict", "interpolation", "old_path", "whole_block"],
)
def test_command_line_keeps_precedence(unified, iceflow, overrides, expected):
    cfg = _config(unified, **iceflow)
    upgrade_unified_config(cfg, overrides)
    assert "unified" not in cfg.processes.iceflow
    for path, value in expected.items():
        assert OmegaConf.select(cfg.processes.iceflow, path, default="absent") == value


@pytest.mark.fast
@pytest.mark.unit
@pytest.mark.parametrize("method", ["unified", "Unified"])
def test_method_unified_is_dropped(method):
    cfg = _config({"nbit": 7}, method=method)
    upgrade_unified_config(cfg)
    assert "method" not in cfg.processes.iceflow
    assert cfg.processes.iceflow.nbit == 7


@pytest.mark.fast
@pytest.mark.unit
@pytest.mark.parametrize("unified", [None, {}])
def test_empty_unified_block_is_dropped(unified, panels):
    cfg = _config(unified)
    upgrade_unified_config(cfg)
    assert "unified" not in cfg.processes.iceflow
    assert cfg.processes.iceflow.nbit == 5
    assert "remove it" in panels.getvalue()


@pytest.mark.fast
@pytest.mark.unit
def test_removed_method_raises():
    cfg = _config({"nbit": 7}, method="solved")
    with pytest.raises(ValueError, match="unified is the only ice-flow method"):
        upgrade_unified_config(cfg)


@pytest.mark.fast
@pytest.mark.unit
def test_current_config_is_unchanged(panels):
    cfg = OmegaConf.create({"processes": {"iceflow": {"nbit": 5}}})
    upgrade_unified_config(cfg, ["processes.iceflow.nbit=5"])
    assert OmegaConf.to_container(cfg) == {"processes": {"iceflow": {"nbit": 5}}}
    assert panels.getvalue() == ""


def _validated_config(monkeypatch, tmp_path, experiment: str, overrides: list):
    """Run igm_run without modules and return the iceflow config it validated."""
    folder = tmp_path / "experiment"
    folder.mkdir(exist_ok=True)
    (folder / "params.yaml").write_text(experiment)
    validate = igm_run.check_incompatilities_in_parameters_file
    validated = {}

    def validate_and_record(cfg, cwd):
        validate(cfg, cwd)
        validated["cfg"] = OmegaConf.to_container(cfg.processes.iceflow)

    monkeypatch.setattr(
        igm_run, "check_incompatilities_in_parameters_file", validate_and_record
    )
    monkeypatch.setattr(igm_run, "setup_igm_modules", lambda cfg, state: ([],) * 4)
    monkeypatch.chdir(tmp_path)
    run_dir = f"hydra.run.dir={tmp_path / 'outputs'}"
    argv = ["igm_run", "+experiment=params", *overrides, run_dir]
    monkeypatch.setattr(sys, "argv", argv)
    igm_run.main()
    return validated["cfg"]


_HEADER = """# @package _global_
defaults:
  - override /processes:
    - iceflow
processes:
  iceflow:
"""


def test_igm_run_accepts_the_former_unified_level(monkeypatch, tmp_path, panels):
    current = _validated_config(
        monkeypatch,
        tmp_path,
        _HEADER + "    nbit: 7\n    retrain_freq: 3\n    adam:\n      lr: 1.0e-3\n",
        ["processes.iceflow.retrain_freq=9", "processes.iceflow.adam.lr_init=0.01"],
    )
    assert panels.getvalue() == ""

    former = _validated_config(
        monkeypatch,
        tmp_path,
        _HEADER
        + "    method: unified\n    unified:\n      nbit: 7\n      retrain_freq: 3\n"
        + "      adam:\n        lr: 1.0e-3\n        lr_init: 0.5\n",
        [
            "processes.iceflow.unified.retrain_freq=9",
            "processes.iceflow.adam={lr_init:0.01}",
        ],
    )
    out = panels.getvalue()
    assert "deprecated parameters (command line)" in out
    assert "deprecated parameters (yaml)" in out
    assert former == current
    assert (current["nbit"], current["retrain_freq"]) == (7, 9)
    assert (current["adam"]["lr"], current["adam"]["lr_init"]) == (1.0e-3, 0.01)


def test_igm_run_old_override_of_a_key_only_in_the_old_block(
    monkeypatch, tmp_path, panels
):
    validated = _validated_config(
        monkeypatch,
        tmp_path,
        _HEADER + "    unified:\n      network:\n        params:\n          foo: 1\n",
        ["processes.iceflow.unified.network.params.foo=2"],
    )
    assert validated["network"]["params"]["foo"] == 2
