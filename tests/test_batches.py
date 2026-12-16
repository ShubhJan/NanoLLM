import unittest

import torch

from nanollm.data.batches import batch


def seeded(seed=42):
    return torch.Generator().manual_seed(seed)


class BatchTests(unittest.TestCase):
    def test_only_window(self):
        x, y = batch(torch.tensor([8, 0, 5, 2]), 2, 3, generator=seeded())
        self.assertEqual(x.tolist(), [[8, 0, 5]] * 2)
        self.assertEqual(y.tolist(), [[0, 5, 2]] * 2)
        for tensor in (x, y):
            self.assertEqual(tensor.shape, (2, 3))
            self.assertEqual(tensor.dtype, torch.long)

    def test_last_start_and_shift(self):
        x, y = batch(torch.arange(5), 32, 3, generator=seeded())
        self.assertIn([1, 2, 3], x.tolist())
        self.assertIn([2, 3, 4], y.tolist())
        self.assertTrue(torch.equal(x + 1, y))
        self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))

    def test_independent_reproducible_splits(self):
        first, second, validation = seeded(), seeded(), seeded(43)
        for _ in range(2):
            x, y = batch(torch.arange(20), 4, 5, generator=first)
            vx, vy = batch(torch.arange(20, 40), 4, 5, generator=validation)
            xx, yy = batch(torch.arange(20), 4, 5, generator=second)
            self.assertTrue(torch.equal(x, xx) and torch.equal(y, yy))
            self.assertTrue(x.max() < 20 and y.max() < 20)
            self.assertTrue(vx.min() >= 20 and vy.min() >= 20)

    def test_invalid_sequences(self):
        for seq in (torch.arange(3), torch.ones(8), torch.arange(8).view(2, 4)):
            with self.assertRaises(ValueError):
                batch(seq, 1, 3, generator=seeded())

    def test_invalid_parameters(self):
        for bad in (0, -1, True, 1.5):
            for b, t in ((bad, 2), (2, bad)):
                with self.assertRaises(ValueError):
                    batch(torch.arange(8), b, t, generator=seeded())
