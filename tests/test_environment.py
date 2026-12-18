"""Small deterministic checks for the Phase 0.5 CPU environment."""

import unittest

import torch


class EnvironmentTests(unittest.TestCase):
    def test_cpu_runtime(self):
        print(f"PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}, "
              f"CPU threads: {torch.get_num_threads()}")
        # Test CPU operations on any compatible build. CI checks the exact CPU pin.
        self.assertEqual(torch.ones(1, device="cpu").device.type, "cpu")
        self.assertGreater(torch.get_num_threads(), 0)

    def test_tensor_addition(self):
        left = torch.tensor([1, 2, 3], dtype=torch.int64)
        right = torch.tensor([4, 5, 6], dtype=torch.int64)
        result = left + right
        self.assertEqual(result.shape, (3,))
        self.assertEqual(result.dtype, torch.int64)
        self.assertEqual(result.device.type, "cpu")
        self.assertEqual(result.tolist(), [5, 7, 9])

    def test_matrix_multiplication(self):
        matrix = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
        column = torch.tensor([[2], [0], [-1]], dtype=torch.float32)
        product = matrix @ column
        self.assertEqual(product.shape, (2, 1))
        self.assertEqual(product.dtype, torch.float32)
        self.assertEqual(product.tolist(), [[-1.0], [2.0]])

    def test_autograd(self):
        x = torch.tensor(3.0, requires_grad=True)
        loss = x.square()
        self.assertEqual(loss.item(), 9.0)
        loss.backward()
        self.assertEqual(x.grad.item(), 6.0)

    def test_sgd_step(self):
        weight = torch.nn.Parameter(torch.tensor(3.0))
        optimizer = torch.optim.SGD([weight], lr=0.25)
        optimizer.zero_grad()
        loss = (weight - 1).square()
        loss.backward()
        self.assertEqual(weight.grad.item(), 4.0)
        optimizer.step()
        self.assertEqual(weight.item(), 2.0)
        self.assertLess((weight.detach() - 1).square().item(), loss.item())
