# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest.mock import patch

import torch

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.rope import _RotateTail, ComplexRoPE
from torchtitan.models.deepseek_v4.attention import DeepSeekV4Attention


class TestPackedRoPETail(unittest.TestCase):
    def setUp(self):
        attention = DeepSeekV4Attention.__new__(DeepSeekV4Attention)
        torch.nn.Module.__init__(attention)
        attention.rope = ComplexRoPE.Config(dim=8, max_context_length=16).build()
        attention.rope_head_dim = 8
        attention.packed_rope_tail = True
        self.attention = attention
        self.query = torch.randn(6, 2, 16, dtype=torch.bfloat16, requires_grad=True)
        self.positions = torch.tensor([0, 3, 4, 1, 2, 0])
        self.addCleanup(LocalCompileConfig().apply)

    def test_cpu_and_bitwise_mode_keep_native_rope(self):
        self.assertFalse(self.attention._can_pack_rope_tail(self.query))
        LocalCompileConfig(
            regions=["dsv4_packed_rope_tail"], bitwise_only=True
        ).apply()
        with patch.object(_RotateTail, "apply", side_effect=AssertionError("packed")):
            actual = self.attention._apply_packed_rope_tail(
                self.query, None, self.positions, inverse=True
            )
        expected = self.attention._apply_split_rope_tail(
            self.query, None, self.positions, inverse=True
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_compiled_tail_accepts_odd_offset_gradient(self):
        class AotEagerConfig(LocalCompileConfig):
            @staticmethod
            def _compile(reference, **kwargs):
                kwargs.pop("options", None)
                return torch.compile(reference, backend="aot_eager", **kwargs)

        AotEagerConfig(regions=["dsv4_packed_rope_tail"]).apply()
        # Invoke the region directly to validate its AOT backward on CPU.
        actual = self.attention._apply_packed_rope_tail(
            self.query, None, self.positions, inverse=True
        )
        expected = self.attention._apply_split_rope_tail(
            self.query, None, self.positions, inverse=True
        )
        gradients = torch.randn(self.query.numel() + 1, dtype=self.query.dtype)
        odd_offset = gradients[1:].view(self.query.shape)
        for upstream in (gradients[:-1].view(self.query.shape), odd_offset):
            (got,) = torch.autograd.grad(actual, self.query, upstream, retain_graph=True)
            (want,) = torch.autograd.grad(expected, self.query, upstream, retain_graph=True)
            torch.testing.assert_close(got, want, rtol=0, atol=0)
