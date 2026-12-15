import warnings
from typing import Any, Dict

import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State
from igm.processes.iceflow.bcs.utils import init_bcs
from igm.processes.iceflow.networks import NormalizationsDict
from igm.processes.iceflow.networks.architectures import Architectures
from igm.processes.iceflow.networks.architectures.utils import (
    build_network_params,
)
from igm.processes.iceflow.networks.artifacts import load_emulator_artifact
from igm.processes.iceflow.networks.legacy import (
    load_legacy_emulator,
    resolve_legacy_emulator,
)
from igm.utils.math.precision import normalize_precision

from .interface import InterfaceMapping


def mapping_args_for_model(
    cfg: DictConfig, state: State, model: tf.keras.Model
) -> Dict[str, Any]:
    """Pack the network-mapping kwargs around an already-constructed model.

    Used by the pretraining-resume path, which loads the model from and
    just needs the surrounding BCs / Nz / output_scale / precision.
    """
    cfg_numerics = cfg.processes.iceflow.numerics
    cfg_iceflow = cfg.processes.iceflow

    state.iceflow_model = model
    bcs = init_bcs(cfg, state, cfg_iceflow.bcs)

    return {
        "bcs": bcs,
        "network": state.iceflow_model,
        "Nz": cfg_numerics.Nz,
        "output_scale": float(cfg_iceflow.network.output_scale),
        "precision": cfg_numerics.precision,
    }


class InterfaceNetwork(InterfaceMapping):
    @staticmethod
    def get_mapping_args(cfg: DictConfig, state: State) -> Dict[str, Any]:
        cfg_numerics = cfg.processes.iceflow.numerics
        cfg_iceflow = cfg.processes.iceflow

        if cfg_iceflow.network.pretrained:
            pretrained_path = cfg_iceflow.network.pretrained_path
            if not pretrained_path:
                raise ValueError(
                    "❌ processes.iceflow.network.pretrained is true but "
                    "network.pretrained_path is empty. Set it to an emulator shipped "
                    "with igm (dahunet.keras, dahunet_mini.keras, dahunet_micro.keras, "
                    "dahunet_edu.keras, or a legacy folder such as "
                    "pinnbp_10_4_cnn_16_32_2_1_a), or to the path of your own emulator."
                )
            legacy_path = resolve_legacy_emulator(
                pretrained_path, getattr(state, "original_cwd", None)
            )
            if legacy_path is not None:
                iceflow_model = load_legacy_emulator(
                    legacy_path, cfg, cfg_iceflow.inputs
                )
            else:
                dtype = normalize_precision(cfg_numerics.precision)
                # might be worth breaking this out into a util with clear message to indicate a swap in precision
                tf.keras.mixed_precision.set_global_policy(
                    "float64" if tf.as_dtype(dtype) == tf.float64 else "float32"
                )
                iceflow_model = load_emulator_artifact(
                    pretrained_path,
                    cfg=cfg,
                    expected_inputs=cfg_iceflow.inputs,
                    base_dir=getattr(state, "original_cwd", None),
                )
        else:
            # Apply the requested precision before constructing a new model.
            dtype = normalize_precision(cfg_numerics.precision)
            tf.keras.mixed_precision.set_global_policy(
                "float64" if tf.as_dtype(dtype) == tf.float64 else "float32"
            )
            # should this still be a warning? Maybe we just need to make the themed
            # message very clear... it's perfectly valid after all.
            warnings.warn("No pretrained emulator selected. Starting from scratch.")

            # Deterministic from-scratch runs: seed the RNGs (weight init) AND force
            # deterministic GPU kernels. Without op-determinism, non-deterministic
            # conv/reduction atomics make the ill-conditioned inversion diverge run to
            # run even at a fixed seed. null keeps the previous fresh-randomness path.
            seed = cfg_iceflow.network.get("seed", None)
            if seed is not None:
                tf.config.experimental.enable_op_determinism()
                tf.keras.utils.set_random_seed(int(seed))

            nb_inputs = len(cfg_iceflow.inputs)

            arch_name = str(cfg_iceflow.network.architecture).lower()
            if arch_name not in Architectures:
                raise ValueError(
                    f"Unknown network architecture: {arch_name}. "
                    f"Available: {list(Architectures.keys())}"
                )

            arch_cls = Architectures[arch_name]
            iceflow_model = arch_cls(
                input_names=list(cfg_iceflow.inputs),
                Nz=int(cfg_numerics.Nz),
                network_params=build_network_params(
                    cfg_iceflow.network, arch_cls, precision=cfg_numerics.precision
                ),
            )

            # Attach the input normalizer. During pretraining the trainer
            # supplies its own; otherwise read the cfg.
            if cfg.get("assimilations") and "pretraining" in cfg.assimilations:
                iceflow_model.input_normalizer = None
            else:
                method = str(cfg_iceflow.normalization.method)
                if method not in NormalizationsDict:
                    raise ValueError(f"Unknown normalizing method: {method}")
                normalizing_class = NormalizationsDict[method]

                if method == "adaptive":
                    normalizing_layer = normalizing_class(nb_inputs)
                elif method == "fixed":
                    fixed = cfg_iceflow.normalization.fixed
                    missing = [
                        k
                        for k in cfg_iceflow.inputs
                        if k not in fixed.inputs_offsets
                        or k not in fixed.inputs_variances
                    ]
                    if missing:
                        raise ValueError(
                            f"Fixed normalization has no scale for input(s) {missing}; add them "
                            "to processes.iceflow.normalization.fixed.inputs_offsets "
                            "and inputs_variances."
                        )
                    normalizing_layer = normalizing_class(
                        {k: fixed.inputs_offsets[k] for k in cfg_iceflow.inputs},
                        {k: fixed.inputs_variances[k] for k in cfg_iceflow.inputs},
                    )
                else:
                    normalizing_layer = normalizing_class()

                iceflow_model.input_normalizer = normalizing_layer

        state.iceflow_model = iceflow_model

        if cfg_iceflow.network.fp16_inference:
            # fp16 gradients underflow: forward runs only, nothing that trains or
            # differentiates through the network (retraining, assimilations)
            nbits = [cfg_iceflow[k] for k in ("nbit", "nbit_init", "nbit_warmup")]
            if (
                not cfg_iceflow.network.pretrained
                or cfg.get("assimilations")
                or max(nbits) > 0
            ):
                raise ValueError(
                    "fp16_inference is for forward runs of a pretrained network that is "
                    "not retrained: needs network.pretrained true, no assimilations, and "
                    f"nbit, nbit_init, nbit_warmup <= 0 (got {nbits})"
                )
            core = getattr(iceflow_model, "core", iceflow_model)
            if not hasattr(core, "set_inference_precision"):
                raise ValueError(
                    f"fp16_inference is not supported by {type(core).__name__}"
                )
            core.set_inference_precision("float16")

        bcs = init_bcs(cfg, state, cfg_iceflow.bcs)

        return {
            "bcs": bcs,
            "network": state.iceflow_model,
            "Nz": cfg_numerics.Nz,
            "output_scale": float(cfg_iceflow.network.output_scale),
            "precision": cfg_numerics.precision,
        }
