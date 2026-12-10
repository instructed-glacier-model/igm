#!/usr/bin/env python3
# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

from typing import Any, Callable, Dict, Optional

import tensorflow as tf
from omegaconf import DictConfig

from igm.processes.iceflow.mappings import Mapping
from igm.utils.schedule import value_at

from ..halt import Halt, InterfaceHalt
from ..optimizer import Optimizer
from .interface import InterfaceOptimizer, Status


class InterfaceTrustRegion(InterfaceOptimizer):
    @staticmethod
    def get_optimizer_args(
        cfg: DictConfig,
        cost_fn: Callable[[tf.Tensor, tf.Tensor, tf.Tensor], tf.Tensor],
        map: Mapping,
    ) -> Dict[str, Any]:
        cfg_iceflow = cfg.processes.iceflow
        cfg_numerics = cfg.processes.iceflow.numerics

        halt_args = InterfaceHalt.get_halt_args(cfg)
        halt = Halt(**halt_args)

        return {
            "cost_fn": cost_fn,
            "map": map,
            "halt": halt,
            "iter_max": value_at(cfg_iceflow.nbit),
            "damping": cfg_iceflow.trust_region.damping,
            "print_cost": cfg_iceflow.display.print_cost,
            "print_cost_freq": cfg_iceflow.display.print_cost_freq,
            "precision": cfg_numerics.precision,
            "ord_grad_u": cfg_numerics.ord_grad_u,
            "ord_grad_theta": cfg_numerics.ord_grad_theta,
            "debug_mode": cfg_iceflow.network.debug_mode,
            "debug_freq": cfg_iceflow.network.debug_freq,
            "cg_max_iter": cfg_iceflow.trust_region.cg_max_iter,
            "cg_tol": cfg_iceflow.trust_region.cg_tol,
            "delta_init": cfg_iceflow.trust_region.delta_init,
            "delta_max": cfg_iceflow.trust_region.delta_max,
            "eta": cfg_iceflow.trust_region.eta,
        }

    @staticmethod
    def set_optimizer_params(
        cfg: DictConfig,
        status: Status,
        optimizer: Optimizer,
        t: Optional[float] = None,
    ) -> bool:
        cfg_iceflow = cfg.processes.iceflow

        if status == Status.INIT:
            iter_max = cfg_iceflow.nbit_init
        elif status == Status.WARM_UP:
            iter_max = cfg_iceflow.nbit_init
        elif status == Status.DEFAULT:
            iter_max = value_at(cfg_iceflow.nbit, t)
        elif status == Status.IDLE:
            return False
        else:
            raise ValueError(f"❌ Unknown optimizer status: <{status.name}>.")

        damping = tf.constant(cfg_iceflow.trust_region.damping, dtype=tf.float32)
        optimizer.update_parameters(iter_max=iter_max, damping=damping)

        return True
