# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchtitan.components.optim import AdamW, TiledAdamW


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires fused CUDA AdamW")
@pytest.mark.parametrize("offload_fraction", [0.0, 0.5])
def test_tiled_adamw_matches_full_gradient_staging(offload_fraction: float) -> None:
    torch.manual_seed(42)
    params = [
        torch.nn.Parameter(torch.randn(n, device="cuda")) for n in (129, 132)
    ]
    reference_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
    for param in params:
        param.grad_dtype = torch.bfloat16

    def group(ps: list[torch.nn.Parameter]) -> list[dict]:
        return [{"params": ps, "param_names": ["first", "second"]}]

    tiled = TiledAdamW.Config(
        grad_tile_numel=64,
        moment_cpu_offload_fraction=offload_fraction,
    ).build(params=group(params))
    reference = AdamW.Config(
        moment_dtype="bfloat16",
        moment_cpu_offload_fraction=offload_fraction,
    ).build(params=group(reference_params))

    for _ in range(3):
        for param, ref in zip(params, reference_params, strict=True):
            param.grad = torch.randn_like(param, dtype=torch.bfloat16)
            ref.grad = param.grad.float()
        tiled.step()
        reference.step()

        for param, ref in zip(params, reference_params, strict=True):
            torch.testing.assert_close(param, ref, atol=0, rtol=0)
            for key in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    tiled.state[param][key], reference.state[ref][key], atol=0, rtol=0
                )
    assert tiled._grad_tile is not None
    assert tiled._grad_tile.numel() == 64
