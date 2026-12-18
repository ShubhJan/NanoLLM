"""Numerical tests of explicit causal attention. Only tests use PyTorch's oracle."""

import math
import unittest

import torch
from torch.nn import functional as F

from nanollm.model import ModelConfig
from nanollm.model.attention import CausalSelfAttention


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.config = ModelConfig(vocab_size=11, d_model=12, n_layers=1,
                                  n_heads=3, context_length=7, ffn_hidden_dim=16)
        self.layer = CausalSelfAttention(self.config).double().eval()
        self.x = torch.randn(2, 5, 12, dtype=torch.float64)

    def test_projection_and_output_shapes(self):
        q, k, v = self.layer.project_heads(self.x)
        for tensor in (q, k, v):
            self.assertEqual(tensor.shape, (2, 3, 5, 4))
        out, weights = self.layer(self.x, return_weights=True)
        self.assertEqual(out.shape, (2, 5, 12))
        self.assertEqual(weights.shape, (2, 3, 5, 5))
        self.assertTrue(out.requires_grad)
        self.assertFalse(weights.requires_grad)
        self.assertIsNone(weights.grad_fn)
        plain, no_weights = self.layer(self.x)
        self.assertIsNone(no_weights)
        self.assertTrue(torch.equal(plain, out))

    def test_two_position_hand_calculation(self):
        config = ModelConfig(vocab_size=3, d_model=2, n_layers=1, n_heads=1,
                             context_length=2, ffn_hidden_dim=4, bias=False)
        layer = CausalSelfAttention(config).double()
        with torch.no_grad():
            layer.qkv.weight.copy_(torch.eye(2).repeat(3, 1))
            layer.out_proj.weight.copy_(torch.eye(2))
        # Q=K=V=I. Row 0 sees only itself. Row 1 scores are [0, 1/sqrt(2)].
        x = torch.eye(2, dtype=torch.float64).unsqueeze(0)
        out, weights = layer(x, return_weights=True)
        p = 1 / (1 + math.exp(1 / math.sqrt(2)))
        expected = x.new_tensor([[[1, 0], [p, 1 - p]]])
        torch.testing.assert_close(weights[:, 0], expected, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out, expected, rtol=1e-12, atol=1e-12)

    def test_matches_pytorch_causal_reference(self):
        # Project separately, bypassing project_heads and the custom mask.
        projection = self.layer.qkv
        q, k, v = [
            F.linear(self.x, w, b).reshape(2, 5, 3, 4).transpose(1, 2)
            for w, b in zip(projection.weight.chunk(3), projection.bias.chunk(3))
        ]
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        joined = ref.transpose(1, 2).reshape(2, 5, 12)
        expected = F.linear(joined, self.layer.out_proj.weight, self.layer.out_proj.bias)
        actual, _ = self.layer(self.x)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)

    def test_triangle_orientation_and_normalization(self):
        self.assertIn("causal_mask", dict(self.layer.named_buffers()))
        self.assertNotIn("causal_mask", self.layer.state_dict())
        self.assertEqual(self.layer.causal_mask.dtype, torch.bool)
        _, weights = self.layer(self.x, return_weights=True)
        for t in range(5):
            self.assertTrue((weights[:, :, t, :t + 1] > 0).all())
            self.assertEqual(weights[:, :, t, t + 1:].count_nonzero().item(), 0)
        torch.testing.assert_close(weights.sum(-1), self.x.new_ones((2, 3, 5)))

    def test_future_inputs_do_not_affect_prefix(self):
        changed = self.x.clone()
        changed[:, 3:] += 100
        original, _ = self.layer(self.x)
        perturbed, _ = self.layer(changed)
        self.assertTrue(torch.equal(original[:, :3], perturbed[:, :3]))
        self.assertFalse(torch.equal(original[:, 3:], perturbed[:, 3:]))

    def test_single_position_equals_projected_value(self):
        x = self.x[:, :1]
        out, weights = self.layer(x, return_weights=True)
        value = self.layer.qkv(x)[..., 24:]
        torch.testing.assert_close(out, self.layer.out_proj(value))
        self.assertTrue(torch.equal(weights, self.x.new_ones((2, 3, 1, 1))))
