#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Checks for deprecated and legacy parameter names.

Deprecated parameters still work: they are moved to their new place, with a
warning. These are the former processes.iceflow.unified level, whose keys
now sit directly under processes.iceflow, and processes.iceflow.method.

Legacy parameters abort at startup with a clear migration table, rather than
being silently mapped to their new names.
"""

import re
from typing import Any, List, Sequence, Tuple

from hydra.core.override_parser.overrides_parser import OverridesParser
from hydra.core.override_parser.types import Override
from omegaconf import DictConfig, OmegaConf, open_dict
from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

_console = Console()

_UNIFIED = "processes.iceflow.unified"
_METHOD = "processes.iceflow.method"
_UNIFIED_OVERRIDE = re.compile(r"^([+~]*)processes\.iceflow\.unified(\.[^=]*)?(=.*)?$")
_METHOD_OVERRIDE = re.compile(r"^[+~]*processes\.iceflow\.method(=|$)")
_REMOVE = "remove it"
_COLOUR = "dark_orange"
_RELATIVE = re.compile(r"^([+~]*)processes\.iceflow\.")

# (old dotted path, new dotted path or human-readable target)
_LEGACY_KEYS: List[Tuple[str, str]] = [
    # init_<x> moved into sliding: / viscosity:
    (
        "processes.iceflow.physics.init_slidingco",
        "processes.iceflow.physics.sliding.tau_ref (= slidingco * u_ref^(1/m))",
    ),
    (
        "processes.iceflow.physics.init_tau_ref",
        "processes.iceflow.physics.sliding.tau_ref",
    ),
    (
        "processes.iceflow.physics.init_arrhenius",
        "processes.iceflow.physics.viscosity.arrhenius",
    ),
    (
        "processes.iceflow.physics.enhancement_factor",
        "processes.iceflow.physics.viscosity.enhancement_factor",
    ),
    (
        "processes.iceflow.physics.exp_glen",
        "processes.iceflow.physics.viscosity.exponent",
    ),
    (
        "processes.iceflow.physics.regu_glen",
        "processes.iceflow.physics.viscosity.regularization",
    ),
]

# Per-law sliding sub-blocks were flattened; presence of any of these
# indicates the user is still on the pre-step-2 yaml shape.
_SLIDING_LAWS = ("weertman", "regu_coulomb", "budd", "mohr_coulomb")
for _law in _SLIDING_LAWS:
    _LEGACY_KEYS.append(
        (
            f"processes.iceflow.physics.sliding.{_law}",
            "processes.iceflow.physics.sliding (flat keys: regularization, "
            "exponent, u_ref, plus law-specific mu/N_ref/q_exponent/phi/...)",
        )
    )

# Keys removed together with the emulated/solved/diagnostic ice-flow methods:
# (dotted path, what to use instead)
_REMOVED_KEYS: List[Tuple[str, str]] = [
    (
        "processes.iceflow.emulator",
        "processes.iceflow (mapping: network, network.*, nbit, retrain_freq, ...)",
    ),
    (
        "processes.iceflow.solver",
        "processes.iceflow (mapping: identity, optimizer, nbit, ...); "
        "the L-BFGS cap of data_assimilation (solver.nbitmax) is now "
        "assimilations.data_assimilation.optimization.lbfgs_nbitmax",
    ),
    (
        "processes.iceflow.diagnostic",
        "no replacement (the diagnostic method compared emulator and solver)",
    ),
    (
        "processes.iceflow.physics.sliding.slidingco",
        "processes.iceflow.physics.sliding.tau_ref (= slidingco * u_ref^(1/m))",
    ),
]


def check_legacy_keys(cfg: DictConfig) -> None:
    """Abort with a clear migration error if any legacy key is present.

    Called from `igm_run.py` right after Hydra composes the config so the
    user sees the message before anything else runs.
    """
    removed = [
        (old, new)
        for old, new in _REMOVED_KEYS
        if OmegaConf.select(cfg, old, default=None) is not None
    ]
    if removed:
        lines = [f"  - '{old}'  →  {new}" for old, new in removed]
        raise ValueError(
            "❌ Your config uses parameters that have been removed together with "
            "the emulated, solved and diagnostic ice-flow methods. Please remove "
            "them from your yaml file(s):\n" + "\n".join(lines)
        )

    found = [
        (old, new)
        for old, new in _LEGACY_KEYS
        if OmegaConf.select(cfg, old, default=None) is not None
    ]
    if not found:
        return
    lines = [f"  - '{old}'  →  '{new}'" for old, new in found]
    raise ValueError(
        "❌ Your config uses parameter names that have been renamed. "
        "Please update your yaml file(s):\n"
        + "\n".join(lines)
        + "\nSee the IGM 3.1 to 3.2 transition guide of the documentation."
    )


def upgrade_unified_overrides(args: List[str]) -> List[str]:
    """Move command-line overrides of processes.iceflow.unified.* up one level.

    A plain override becomes a ++ override, which also accepts the keys that
    only an old processes.iceflow.unified yaml block defines. Drops
    processes.iceflow.method=unified and prints the renamed overrides.
    """
    upgraded = []
    renamed = []
    for arg in args:
        key = arg.split("=", 1)[0]
        match = _UNIFIED_OVERRIDE.match(arg)
        if match:
            prefix, rest, value = match.groups(default="")
            new_key = f"processes.iceflow{rest}"
            if "~" in prefix and not rest:
                renamed.append((key, _REMOVE))
                continue
            if prefix:
                upgraded.append(f"{prefix}{new_key}{value}")
            else:
                upgraded.append(f"++{new_key}{value}")
            renamed.append((key, f"{prefix}{new_key}"))
        elif _METHOD_OVERRIDE.match(arg):
            if "=" in arg:
                _check_method(arg.split("=", 1)[1].strip("'\""))
            renamed.append((key, _REMOVE))
        else:
            upgraded.append(arg)

    if renamed:
        _print_deprecated("command line", renamed)
    return upgraded


def upgrade_unified_config(cfg: DictConfig, overrides: Sequence[str] = ()) -> None:
    """Move a processes.iceflow.unified block up to processes.iceflow.

    Its values take precedence over processes.iceflow, but not over the
    command-line overrides (as Hydra gives them): those it overwrote are applied
    again. Drops processes.iceflow.method and prints the moved parameters.
    """
    iceflow = OmegaConf.select(cfg, "processes.iceflow")
    if not isinstance(iceflow, DictConfig):
        return
    if "unified" not in iceflow and "method" not in iceflow:
        return

    renamed = []
    leaves: List[str] = []
    if "method" in iceflow:
        _check_method(iceflow.method)
        renamed.append((_METHOD, _REMOVE))
    if "unified" in iceflow:
        block = iceflow.unified
        if OmegaConf.is_dict(block) and len(block) > 0:
            leaves = _leaf_keys(OmegaConf.to_container(block))
            for key in leaves:
                renamed.append((f"{_UNIFIED}.{key}", f"processes.iceflow.{key}"))
        else:
            renamed.append((_UNIFIED, _REMOVE))

    with open_dict(cfg):
        iceflow.pop("method", None)
        unified = iceflow.pop("unified", None)
        if OmegaConf.is_dict(unified):
            iceflow.merge_with(unified)
        for override in OverridesParser.create().parse_overrides(list(overrides)):
            if _overwritten(override.key_or_group, leaves):
                _apply(cfg, override)

    _print_deprecated("yaml", renamed)


def _overwritten(key: str, leaves: Sequence[str]) -> bool:
    """Whether the old block, given by its leaves, overwrote a command-line key.

    Keys under processes.iceflow.unified were applied inside the block by Hydra.
    """
    if key == _UNIFIED or key.startswith(f"{_UNIFIED}."):
        return False
    if key == "processes.iceflow":
        return len(leaves) > 0
    if not key.startswith("processes.iceflow."):
        return False
    relative = key.removeprefix("processes.iceflow.")
    for leaf in leaves:
        if leaf == relative or leaf.startswith(f"{relative}."):
            return True
        if relative.startswith(f"{leaf}."):
            return True
    return False


def _apply(cfg: DictConfig, override: Override) -> None:
    """Apply a command-line override as Hydra does."""
    key = override.key_or_group
    if override.is_delete():
        parent, _, name = key.rpartition(".")
        node = OmegaConf.select(cfg, parent)
        if OmegaConf.is_dict(node) and name in node:
            del node[name]
    else:
        OmegaConf.update(cfg, key, override.value(), merge=True, force_add=True)


def _check_method(method: Any) -> None:
    """Reject an ice-flow method other than unified, the only one left."""
    if str(method).lower() != "unified":
        raise ValueError(
            f"❌ processes.iceflow.method={method} is not available: unified is the "
            "only ice-flow method, and processes.iceflow.method is no longer needed. "
            "Please remove it."
        )


def _leaf_keys(node: Any, prefix: str = "") -> List[str]:
    """Dotted keys of the leaves of a nested dict; lists and empty dicts are leaves."""
    if not isinstance(node, dict) or not node:
        return [prefix]
    keys = []
    for key, value in node.items():
        keys += _leaf_keys(value, f"{prefix}.{key}" if prefix else str(key))
    return keys


def _print_deprecated(source: str, renamed: List[Tuple[str, str]]) -> None:
    """Print the deprecated parameters found in source (yaml or command line)."""
    table = Table(box=None, header_style="dim", padding=(0, 1))
    table.add_column("deprecated", style=_COLOUR, no_wrap=True)
    table.add_column("")
    table.add_column("use instead", style="green")
    for old, new in renamed:
        table.add_row(_RELATIVE.sub(r"\1", old), "→", _RELATIVE.sub(r"\1", new))

    summary = Text(
        "'unified' is no longer a level of processes.iceflow: move these "
        "parameters of processes.iceflow up one level. The old form still works "
        "for now and will stop working in a future IGM release."
    )
    _console.print(
        Panel(
            Group(summary, Text(""), table),
            title=f"[bold {_COLOUR}]⚠  IGM — deprecated parameters ({source})[/]",
            border_style=_COLOUR,
            box=box.ROUNDED,
            padding=(1, 2),
        )
    )
