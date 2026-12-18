"""Independent numerical fixtures for RMSNorm and the gated feedforward layer."""

import math
import unittest

import torch
from torch import nn

from nanollm.model import ModelConfig
from nanollm.model.feedforward import SwiGLU
from nanollm.model.normalization import RMSNorm


class RMSNormTests(unittest.TestCase):
    def test_hand_calculation_and_scale(self):
        norm = RMSNorm(2, eps=3.5)
        self.assertEqual(list(dict(norm.named_parameters())), ["weight"])
        self.assertTrue(norm.weight.requires_grad)
        self.assertTrue(torch.equal(norm.weight, torch.ones(2)))
        with torch.no_grad():
            norm.weight.copy_(torch.tensor([2., -1.]))
        # sqrt((9 + 16)/2 + 3.5) = 4. No mean subtraction.
        torch.testing.assert_close(norm(torch.tensor([3., 4.])), torch.tensor([1.5, -1.]))

    def test_zero_inputs_and_gradients(self):
        norm = RMSNorm(3, eps=0.01)
        x = torch.zeros(2, 4, 3, requires_grad=True)
        out = norm(x)
        self.assertTrue(torch.equal(out, x))
        out.sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 10.0))
        self.assertTrue(torch.equal(norm.weight.grad, torch.zeros(3)))

    def test_last_dimension_and_multiple_ranks(self):
        norm = RMSNorm(2, eps=1)
        for shape in ((2,), (3, 2), (2, 3, 2), (1, 2, 3, 2)):
            x = torch.arange(math.prod(shape), dtype=torch.float64).view(shape)
            expected = []
            for a, b in x.reshape(-1, 2).tolist():
                denominator = math.sqrt((a * a + b * b) / 2 + 1)
                expected.extend((a / denominator, b / denominator))
            result = norm(x)
            self.assertEqual(result.shape, shape)
            torch.testing.assert_close(result, x.new_tensor(expected).view(shape))

    def test_reduced_precision_square_does_not_overflow(self):
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.tensor([[1024., -1024.]], dtype=dtype)
            out = RMSNorm(2)(x)
            self.assertEqual(out.dtype, dtype)
            self.assertTrue(torch.equal(out, x.new_tensor([[1., -1.]])))

    @unittest.skipUnless(hasattr(nn, "RMSNorm"), "PyTorch reference unavailable")
    def test_against_pytorch_with_gradients(self):
        x = torch.tensor([[3., -4., 1.], [2., 5., 0.]], dtype=torch.float64, requires_grad=True)
        norm = RMSNorm(3, eps=1e-4).double()
        ref = nn.RMSNorm(3, eps=1e-4).double()
        actual, expected = norm(x), ref(x)
        torch.testing.assert_close(actual, expected)
        gradients = torch.autograd.grad(actual.sum(), (x, norm.weight))
        reference = torch.autograd.grad(expected.sum(), (x, ref.weight))
        for grad, target in zip(gradients, reference):
            self.assertTrue(torch.isfinite(grad).all())
            torch.testing.assert_close(grad, target)


class SwiGLUTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.config = ModelConfig(7, 2, 1, 1, 4, 3, feedforward="swiglu")
        self.layer = SwiGLU(self.config).double()

    def test_explicit_gate_up_and_down(self):
        layer = self.layer
        with torch.no_grad():
            layer.gate_proj.weight.copy_(torch.tensor([[1, 0], [0, 1], [2, 1]]))
            layer.gate_proj.bias.copy_(torch.tensor([0, 1, 0]))
            layer.up_proj.weight.copy_(torch.tensor([[1, -1], [1, 1], [0, 2]]))
            layer.up_proj.bias.copy_(torch.tensor([1, 0, 0]))
            layer.out_proj.weight.copy_(torch.tensor([[1, 2, 3], [-1, 1, 1]]))
            layer.out_proj.bias.copy_(torch.tensor([0.5, -1.0]))
        # At x=(1,-2), gate logits are (1,-1,0) and up gives (4,-1,-4).
        a = 4 / (1 + math.exp(-1))
        b = 1 / (1 + math.exp(1))
        x = torch.tensor([[[1., -2.]]], dtype=torch.float64)
        expected = x.new_tensor([[[a + 2 * b + 0.5, -a + b - 1]]])
        torch.testing.assert_close(layer(x), expected)

    def test_closed_gate_blocks_value_branch(self):
        with torch.no_grad():
            self.layer.gate_proj.weight.zero_()
            self.layer.gate_proj.bias.zero_()
            self.layer.out_proj.bias.zero_()
        output = self.layer(torch.ones(2, 4, 2, dtype=torch.float64))
        self.assertEqual(output.count_nonzero().item(), 0)

    def test_dimensions_and_gradients(self):
        x = torch.randn(2, 4, 2, dtype=torch.float64, requires_grad=True)
        self.assertEqual(self.layer.gate_proj(x).shape, (2, 4, 3))
        self.assertEqual(self.layer.up_proj(x).shape, (2, 4, 3))
        out = self.layer(x)
        self.assertEqual(out.shape, (2, 4, 2))
        out.square().sum().backward()
        for name, p in self.layer.named_parameters():
            with self.subTest(name=name):
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_parameter_counts_and_dropout(self):
        # 3*2*3 weights and 3+3+2 biases.
        self.assertEqual(sum(p.numel() for p in self.layer.parameters()), 26)
        config = ModelConfig(7, 2, 1, 1, 4, 3, feedforward="swiglu", bias=False, dropout=0.4)
        layer = SwiGLU(config)
        self.assertEqual(sum(p.numel() for p in layer.parameters()), 18)
        self.assertEqual(layer.dropout.p, 0.4)
