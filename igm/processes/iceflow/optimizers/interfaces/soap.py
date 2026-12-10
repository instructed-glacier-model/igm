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


class InterfaceSOAP(InterfaceOptimizer):

    @staticmethod
    def get_optimizer_args(
        cfg: DictConfig,
        cost_fn: Callable[[tf.Tensor, tf.Tensor, tf.Tensor], tf.Tensor],
        map: Mapping,
    ) -> Dict[str, Any]:
        cfg_iceflow = cfg.processes.iceflow
        cfg_numerics = cfg.processes.iceflow.numerics

        halt = Halt(**InterfaceHalt.get_halt_args(cfg))

        return {
            "cost_fn": cost_fn,
            "map": map,
            "halt": halt,
            "lr": cfg_iceflow.soap.lr,
            "beta1": cfg_iceflow.soap.beta1,
            "beta2": cfg_iceflow.soap.beta2,
            "eps": cfg_iceflow.soap.eps,
            "precond_freq": cfg_iceflow.soap.precond_freq,
            "damping": cfg_iceflow.soap.damping,
            "iter_max": value_at(cfg_iceflow.nbit),
            "print_cost": cfg_iceflow.display.print_cost,
            "print_cost_freq": cfg_iceflow.display.print_cost_freq,
            "precision": cfg_numerics.precision,
            "ord_grad_u": cfg_numerics.ord_grad_u,
            "ord_grad_theta": cfg_numerics.ord_grad_theta,
        }

    @staticmethod
    def set_optimizer_params(
        cfg: DictConfig, status: Status, optimizer: Optimizer, t: Optional[float] = None
    ) -> bool:
        cfg_iceflow = cfg.processes.iceflow

        lr = cfg_iceflow.soap.lr

        if status == Status.INIT or status == Status.WARM_UP:
            iter_max = cfg_iceflow.nbit_init
        elif status == Status.DEFAULT:
            iter_max = value_at(cfg_iceflow.nbit, t)
        elif status == Status.IDLE:
            return False
        else:
            iter_max = value_at(cfg_iceflow.nbit, t)

        optimizer.update_parameters(iter_max=iter_max, lr=lr)

        return iter_max > 0
