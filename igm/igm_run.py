#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file
import os
import sys

import tensorflow as tf

from igm.common import (
    State,
    initialize_modules,
    update_modules,
    finalize_modules,
    setup_igm_modules,
    check_module_needs,
    print_gpu_info,
    add_logger,
    write_igm_version,
    download_unzip_and_store,
    print_comp,
    check_incompatilities_in_parameters_file,
)
from igm.common.aliases import load_aliases_from_core_cfg
from igm.common.legacy import (
    check_legacy_keys,
    upgrade_unified_config,
    upgrade_unified_overrides,
)

from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd  # , to_absolute_path
import hydra
import json

OmegaConf.register_new_resolver("get_cwd", lambda x: os.getcwd())
from datetime import datetime


def _configure_gpus(cfg: DictConfig) -> bool:
    """Set memory growth and visible devices for all physical GPUs.

    All three TF GPU-config calls must happen before TF initialises its GPU
    context.  When IGM is invoked inside a shared process (e.g. a pytest run)
    TF may already be initialised; in that case every call raises the same
    RuntimeError.  We catch it once here and return False so callers know the
    configuration was not applied.

    Returns:
        True  — GPU configuration was applied successfully.
        False — TF was already initialised; configuration was skipped.
    """
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        return False

    print([gpus[i] for i in cfg.core.hardware.visible_gpus])
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        selected = [gpus[i] for i in cfg.core.hardware.visible_gpus]
        tf.config.set_visible_devices(selected, "GPU")
        logical_gpus = tf.config.list_logical_devices("GPU")
        print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPU")
        return True
    except RuntimeError as e:
        print(e)
        return False


def main() -> None:
    """Run IGM, accepting the deprecated processes.iceflow.unified overrides."""
    sys.argv = upgrade_unified_overrides(sys.argv)
    run()


@hydra.main(version_base=None, config_path="conf", config_name="config")
def run(cfg: DictConfig) -> None:

    # Move deprecated parameters up and reject legacy ones before doing any work
    upgrade_unified_config(cfg, HydraConfig.get().overrides.task)
    check_legacy_keys(cfg)

    # fp16_inference: let XLA fall back to a default conv algorithm when autotuning
    # runs out of memory, instead of failing (must be set before XLA compiles).
    # select() returns the default when processes or iceflow is not loaded.
    fp16_inference = OmegaConf.select(
        cfg, "processes.iceflow.network.fp16_inference", default=False
    )
    if fp16_inference:
        flag = "--xla_gpu_strict_conv_algorithm_picker=false"
        os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} {flag}".strip()

    state = State()  # class acting as a dictionary
    State.register_aliases(load_aliases_from_core_cfg(cfg.core.aliases))

    state.original_cwd = Path(get_original_cwd())
    state.saveresult = True
    state.start_time = datetime.now()

    write_igm_version(Path(os.getcwd()))

    if cfg.core.check_compat_params:
        check_incompatilities_in_parameters_file(cfg, state.original_cwd)

    if cfg.core.hardware.gpu_info:
        # print([gpus[i] for i in cfg.core.hardware.visible_gpus])
        print_gpu_info()

    if _configure_gpus(cfg) and len(tf.config.list_logical_devices("GPU")) > 1:
        raise NotImplementedError(
            "Strategies for multiple GPUs are not yet implemented. Please make only one GPU visible."
        )
        # strategy = tf.distribute.MirroredStrategy()
    else:
        # if there is only one visible GPU, the id will be 0! Even when choosing a GPU that has index 4, it will only be 0 after configuring visible devices!
        # However, apply_gradients is having issues... so we have to update that first!
        # strategy = tf.distribute.OneDeviceStrategy(device="/gpu:0")
        strategy = tf.distribute.get_strategy()

    if cfg.core.logging:
        add_logger(cfg=cfg, state=state)
        tf.get_logger().setLevel(cfg.core.tf_logging_level)

    if cfg.core.print_params:
        print(OmegaConf.to_yaml(cfg))

    if not cfg.core.url_data == "":
        folder_path = state.original_cwd.joinpath(cfg.core.folder_data)
        expected_files = []
        nc_file = OmegaConf.select(cfg, "inputs.load_ncdf.input_file")
        if nc_file:
            expected_files.append(nc_file)
        if OmegaConf.select(cfg, "inputs.local.type") == "netcdf":
            expected_files.append(cfg.inputs.local.filename)
        download_unzip_and_store(cfg.core.url_data, folder_path, expected_files)

    (
        imported_inputs_modules,
        imported_processes_modules,
        imported_assimilations_modules,
        imported_outputs_modules,
    ) = setup_igm_modules(cfg, state)

    for input_method in imported_inputs_modules:
        input_method.run(cfg, state)

    for output_method in imported_outputs_modules:
        # TODO: would be cleaner to have inside setup_igm_modules...
        if not hasattr(output_method, "initialize"):
            raise ValueError(
                "Output methods must have an 'initialize' method defined (in addition to a 'run' method)."
            )
        output_method.initialize(cfg, state)

    # Assimilations run before processes at every lifecycle stage.
    combined_modules = imported_assimilations_modules + imported_processes_modules

    with strategy.scope():
        initialize_modules(combined_modules, cfg, state)
        if cfg.core.check_module_needs:
            check_module_needs(combined_modules, state, cfg)
        update_modules(combined_modules, imported_outputs_modules, cfg, state)
        finalize_modules(combined_modules, cfg, state)

    if cfg.core.print_comp:
        print_comp(state)

    state.end_time = datetime.now()
    state.runtime = (state.end_time - state.start_time).total_seconds()

    if hasattr(state, "score"):
        score = state.score
        with open("_igm_score.json", "w") as f:
            json.dump(score, f)
    else:
        score = float("inf")

    return score


if __name__ == "__main__":
    main()
