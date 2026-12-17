# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bounded FP32 gradient staging for fused AdamW."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import torch

from torchtitan.components.optim.optimizer import AdamW, MomentDType
from torchtitan.distributed.utils import get_local_tensor

if TYPE_CHECKING:
    from torchtitan.distributed.parallelism_context import ParallelismContext


class TiledAdamW(AdamW):
    """Update FP32 weights from BF16 gradients and moments on one CUDA device."""

    @dataclass(kw_only=True, slots=True)
    class Config(AdamW.Config):
        moment_dtype: MomentDType = "bfloat16"
        grad_tile_numel: int = 64 * 1024 * 1024

        def __post_init__(self) -> None:
            super(TiledAdamW.Config, self).__post_init__()
            if self.moment_dtype != "bfloat16" or self.fused is not True:
                raise ValueError("TiledAdamW requires fused AdamW and BF16 moments")
            if self.grad_tile_numel <= 0:
                raise ValueError("grad_tile_numel must be positive")

    def __init__(
        self,
        config: Config,
        *,
        params: Iterable[dict[str, Any]] | Iterable[torch.Tensor],
        parallelism_context: ParallelismContext | None = None,
    ) -> None:
        super().__init__(
            config, params=params, parallelism_context=parallelism_context
        )
        self.grad_tile_numel = config.grad_tile_numel
        self._grad_tile: torch.Tensor | None = None
        # GradScaler unscales and checks the gradients before calling step.
        self._step_supports_amp_scaling = False

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> None:
        if closure is not None:
            raise ValueError("TiledAdamW does not support a closure")

        params_with_grads = []
        device = None if self._grad_tile is None else self._grad_tile.device
        for group in self.param_groups:
            if group["capturable"] or group["amsgrad"] or group["differentiable"]:
                raise ValueError("TiledAdamW requires eager, non-AMSGrad AdamW")
            for param in group["params"]:
                if param.grad is None:
                    continue
                state = self.state[param]
                weight, grad, moment, variance = (
                    get_local_tensor(t)
                    for t in (param, param.grad, state["exp_avg"], state["exp_avg_sq"])
                )
                device = weight.device if device is None else device
                if (
                    device.type != "cuda"
                    or weight.dtype != torch.float32
                    or weight.device != device
                    or grad.dtype != torch.bfloat16
                    or moment.dtype != torch.bfloat16
                    or variance.dtype != torch.bfloat16
                    or any(
                        t.device != device
                        or t.shape != weight.shape
                        or not t.is_contiguous()
                        for t in (weight, grad, moment, variance)
                    )
                ):
                    raise ValueError(
                        "TiledAdamW requires contiguous FP32 weights and BF16 "
                        "gradients and moments on one CUDA device"
                    )
                params_with_grads.append(
                    (group, state["step"], weight, grad, moment, variance)
                )

        max_numel = max(
            (weight.numel() for _, _, weight, *_ in params_with_grads), default=0
        )
        if max_numel and self._grad_tile is None:
            self._grad_tile = torch.empty(
                min(max_numel, self.grad_tile_numel), dtype=torch.float32, device=device
            )

        for group, step, weight, grad, moment, variance in params_with_grads:
            step.add_(1)
            if not weight.numel():
                continue
            tile = self._grad_tile
            assert tile is not None
            weight, grad, moment, variance = (
                t.view(-1) for t in (weight, grad, moment, variance)
            )
            beta1, beta2 = group["betas"]
            for offset in range(0, weight.numel(), tile.numel()):
                end = min(offset + tile.numel(), weight.numel())
                chunk = slice(offset, end)
                staged_grad = tile[: end - offset].copy_(grad[chunk])
                torch._fused_adamw_(
                    [weight[chunk]],
                    [staged_grad],
                    [moment[chunk]],
                    [variance[chunk]],
                    [],
                    [step],
                    lr=group["lr"],
                    beta1=beta1,
                    beta2=beta2,
                    weight_decay=group["weight_decay"],
                    eps=group["eps"],
                    amsgrad=False,
                    maximize=group["maximize"],
                )
