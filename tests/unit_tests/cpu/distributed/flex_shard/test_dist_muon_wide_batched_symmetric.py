# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
from torch._inductor import utils as inductor_utils

from torchtitan.components.optim.optimizer import DistMuon
from torchtitan.distributed.flex_shard import dist_muon


_COEFFICIENTS = ((3.4445, -4.7750, 2.0315),) * 8 + ((2.0, -1.5, 0.5),) * 2
_VENDOR = "torch._vendor.quack.gemm_interface"


class TestWideBatchedSymmetricMuon(unittest.TestCase):
    def test_optimizer_config_opt_in(self):
        config = DistMuon.Config(
            pattern=".*", compute_sharding_by_fqn={}, bucket_configs=()
        )
        self.assertFalse(config.use_wide_batched_symmetric_mm)
        with patch.object(dist_muon.DistMuon, "__init__", return_value=None) as init:
            config.build(params=[])
            self.assertFalse(init.call_args.kwargs["use_wide_batched_symmetric_mm"])
            config.use_wide_batched_symmetric_mm = True
            config.build(params=[])
            self.assertTrue(init.call_args.kwargs["use_wide_batched_symmetric_mm"])

    def test_selects_validated_geometry_and_iteration_count(self):
        candidate = SimpleNamespace(
            shape=(128, 2048, 4096), device=torch.device("cuda")
        )
        kernel = object()
        select = dist_muon._wide_batched_symmetric_mm
        with (
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)),
            patch.object(
                dist_muon, "_load_wide_batched_symmetric_mm", return_value=kernel
            ) as load,
        ):
            self.assertIs(select(candidate, _COEFFICIENTS, transposed=False), kernel)
            self.assertIsNone(select(candidate, _COEFFICIENTS, transposed=True))
            self.assertIsNone(select(candidate, _COEFFICIENTS[:5], transposed=False))
            zero_c = (*_COEFFICIENTS[:-1], (2.0, -1.5, 0.0))
            self.assertIsNone(select(candidate, zero_c, transposed=False))
            candidate.shape = (64, 2048, 4096)
            self.assertIsNone(select(candidate, _COEFFICIENTS, transposed=False))
            candidate.shape = (128, 2048, 4096)
            with patch.object(
                torch.cuda, "get_device_capability", return_value=(10, 0)
            ):
                self.assertIsNone(select(candidate, _COEFFICIENTS, transposed=False))
            load.assert_called_once_with()

    def test_vendor_compatibility_is_checked_before_selection(self):
        load = dist_muon._load_wide_batched_symmetric_mm
        load.cache_clear()
        self.addCleanup(load.cache_clear)
        vendor = ModuleType(_VENDOR)

        def gemm_symmetric(left, right, *, C=None, alpha=1.0, beta=1.0):
            return left @ right

        def requires_c(left, right, *, C, alpha=1.0, beta=1.0):
            return torch.baddbmm(C, left, right, alpha=alpha, beta=beta)

        vendor.gemm_symmetric = gemm_symmetric
        with (
            patch.object(inductor_utils, "ensure_cute_available", return_value=False),
            patch.dict(sys.modules, {_VENDOR: vendor}),
        ):
            self.assertIsNone(load())
        load.cache_clear()
        with patch.object(inductor_utils, "ensure_cute_available", side_effect=ValueError):
            self.assertIsNone(load())
        with patch.object(inductor_utils, "ensure_cute_available", return_value=True):
            load.cache_clear()
            with patch.dict(sys.modules, {_VENDOR: None}):
                self.assertIsNone(load())
            load.cache_clear()
            with patch.dict(sys.modules, {_VENDOR: vendor}):
                self.assertIs(load(), gemm_symmetric)
                load.cache_clear()
                vendor.gemm_symmetric = torch.mm
                self.assertIsNone(load())
                load.cache_clear()
                vendor.gemm_symmetric = requires_c
                self.assertIsNone(load())

    def test_stock_fallback_and_batched_polynomial_rounding(self):
        generator = torch.Generator().manual_seed(912)
        update = torch.randn(4, 16, 32, dtype=torch.bfloat16, generator=generator)
        args = dict(ns_coefficients=_COEFFICIENTS, ns_steps=10, eps=1e-7)
        direction = dist_muon._zeropower_via_newtonschulz
        calls = []

        def gemm_symmetric(left, right, *, C=None, alpha=1.0, beta=1.0):
            calls.append((C is not None, alpha, beta))
            if C is None:
                return left @ right
            return torch.baddbmm(C, left, right, alpha=alpha, beta=beta)

        with patch.object(
            dist_muon, "_wide_batched_symmetric_mm", return_value=None
        ) as select:
            stock = direction(update, **args)
            select.assert_not_called()
            fallback = direction(update, **args, use_wide_batched_symmetric_mm=True)
            select.assert_called_once()
        torch.testing.assert_close(fallback, stock, rtol=0, atol=0)
        with patch.object(
            dist_muon, "_wide_batched_symmetric_mm", return_value=gemm_symmetric
        ):
            actual = direction(update, **args, use_wide_batched_symmetric_mm=True)
        expected = [
            call
            for _, b, c in _COEFFICIENTS
            for call in ((False, 1.0, 1.0), (True, c, b))
        ]
        self.assertEqual(calls, expected)
        torch.testing.assert_close(actual, stock, rtol=0, atol=0)
