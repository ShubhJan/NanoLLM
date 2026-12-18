"""Tests for adjacent-coordinate rotary positions and their use in attention."""

import math
import unittest

import torch

from nanollm.model import ModelConfig
from nanollm.model.attention import CausalSelfAttention
from nanollm.model.rope import RotaryEmbedding


class RotaryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.rope = RotaryEmbedding(4, 10, theta=4.0)
        self.x = torch.randn(2, 3, 5, 4, dtype=torch.float64)

    def test_known_angles_and_pair_order(self):
        # Dh=4 and theta=4 give frequencies 1 and 1/2. At p=1 the
        # first pair is a unit x vector and the second is twice a y vector.
        x = self.x.new_tensor([[[[1, 0, 0, 2]]]])
        expected = [math.cos(1), math.sin(1), -2 * math.sin(0.5), 2 * math.cos(0.5)]
        actual = self.rope(x, offset=1)
        torch.testing.assert_close(actual.flatten(), x.new_tensor(expected), atol=1e-12, rtol=0)

    def test_zero_identity_and_preserved_magnitude(self):
        out = self.rope(self.x)
        self.assertEqual(out.shape, self.x.shape)
        self.assertTrue(torch.equal(out[:, :, 0], self.x[:, :, 0]))
        torch.testing.assert_close(out.norm(dim=-1), self.x.norm(dim=-1))

    def test_offset_matches_contiguous_slice(self):
        part = self.rope(self.x[:, :, 2:], offset=2)
        torch.testing.assert_close(part, self.rope(self.x)[:, :, 2:])
        self.assertEqual(self.rope(self.x, offset=5).shape, self.x.shape)
        for offset in (-1, 6, True, 1.5):
            with self.assertRaises(ValueError):
                self.rope(self.x, offset=offset)
        with self.assertRaises(ValueError):
            RotaryEmbedding(3, 10)

    def test_relative_position_dot_product(self):
        q = self.x[:, :, :1]
        k = self.x[:, :, 1:2]
        # R(2)q dot R(5)k = q dot R(3)k, also invariant to a shared shift.
        dot = (self.rope(q, offset=2) * self.rope(k, offset=5)).sum(-1)
        torch.testing.assert_close(dot, (q * self.rope(k, offset=3)).sum(-1))
        shifted = (self.rope(q, offset=4) * self.rope(k, offset=7)).sum(-1)
        torch.testing.assert_close(dot, shifted)

    def test_reusable_nonpersistent_tables_and_dtype(self):
        self.assertEqual(set(dict(self.rope.named_buffers())), {"cos", "sin"})
        self.assertEqual(len(self.rope.state_dict()), 0)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            x = self.x.to(dtype)
            out = self.rope(x)
            self.assertEqual(out.device, x.device)
            self.assertEqual(out.dtype, x.dtype)
            torch.testing.assert_close(out, self.rope(x.double()).to(dtype))

    def test_attention_rotates_only_q_and_k(self):
        config = ModelConfig(7, 8, 1, 2, 8, 12, position_encoding="rope", rope_theta=4.0)
        layer = CausalSelfAttention(config).double()
        x = torch.randn(2, 3, 8, dtype=torch.float64)
        raw = [t.reshape(2, 3, 2, 4).transpose(1, 2) for t in layer.qkv(x).chunk(3, dim=-1)]
        q, k, v = layer.project_heads(x, position_offset=2)
        for actual, initial in zip((q, k), raw[:2]):
            self.assertEqual(actual.shape, (2, 2, 3, 4))
            torch.testing.assert_close(actual, self.rope(initial, offset=2))
        self.assertTrue(torch.equal(v, raw[2]))
        out, weights = layer(x, return_weights=True, position_offset=2)
        reference = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        joined = reference.transpose(1, 2).reshape(2, 3, 8)
        torch.testing.assert_close(out, layer.out_proj(joined))
        self.assertEqual(weights.triu(1).count_nonzero().item(), 0)
        torch.testing.assert_close(weights.sum(-1), x.new_ones((2, 2, 3)))
        changed = x.clone()
        changed[:, 2] += 7
        other, _ = layer(changed, position_offset=2)
        self.assertTrue(torch.equal(out[:, :2], other[:, :2]))
