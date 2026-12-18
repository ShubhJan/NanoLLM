"""Small distributions with known probabilities and exact candidate sets."""

import math
import unittest

import torch

from nanollm.inference.sampling import Sampling, probabilities, sample_next


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.logits = torch.tensor([1., 4., 2., 3.], dtype=torch.float64).log()

    def test_greedy_and_tie(self):
        rng = torch.Generator().manual_seed(42)
        state = rng.get_state()
        for logits in (self.logits, torch.tensor([-4., 2., 2.])):
            token, p = sample_next(logits, Sampling(0), generator=rng)
            self.assertEqual((token, p), (1, 1.0))
        self.assertTrue(torch.equal(state, rng.get_state()))
        self.assertEqual(probabilities(self.logits, Sampling(0)).tolist(), [0, 1, 0, 0])

    def test_temperature(self):
        logits = torch.tensor([0., math.log(4)], dtype=torch.float64)
        for t, p in ((1, 4/5), (2, 2/3), (0.5, 16/17)):
            self.assertAlmostEqual(probabilities(logits, Sampling(t))[1].item(), p)

    def test_top_k_exact_count_and_clamping(self):
        original = self.logits.clone()
        for k, expected in ((2, [0., 4/7, 0., 3/7]), (100, [0.1, 0.4, 0.2, 0.3])):
            torch.testing.assert_close(probabilities(self.logits, Sampling(top_k=k)),
                                       self.logits.new_tensor(expected))
        self.assertTrue(torch.equal(original, self.logits))
        self.assertEqual(probabilities(torch.ones(4), Sampling(top_k=2)).tolist(), [0.5, 0.5, 0, 0])

    def test_top_p_includes_crossing_token_and_handles_exact_boundary(self):
        # Sorted masses .4, .3, .2, .1. At p=.6 the second candidate is essential.
        p = probabilities(self.logits, Sampling(top_p=0.6))
        torch.testing.assert_close(p, self.logits.new_tensor([0, 4/7, 0, 3/7]))
        equal = probabilities(torch.zeros(4), Sampling(top_p=0.5))
        self.assertEqual(equal.tolist(), [0.5, 0.5, 0, 0])
        self.assertEqual(probabilities(self.logits, Sampling(top_p=0.01)).tolist(), [0, 1, 0, 0])

    def test_combined_filters_renormalize_after_k(self):
        # Square roots at T=2 give masses 4:3:2:1. Top-2 makes 4/7 exceed p=.55.
        logits = self.logits * 2
        self.assertEqual(probabilities(logits, Sampling(2, 2, 0.55)).tolist(), [0, 1, 0, 0])
        p = probabilities(logits, Sampling(2, 3, 0.75))
        torch.testing.assert_close(p, logits.new_tensor([0, 4/7, 0, 3/7]))

    def test_numerical_extremes_and_single_candidate(self):
        for scores in (torch.tensor([123.]), torch.tensor([-1e30, 1e30, 0.])):
            for t in (1e-300, 1.0, 1e100):
                p = probabilities(scores, Sampling(t, 5, 0.95))
                self.assertTrue(torch.isfinite(p).all() and (p >= 0).all())
                self.assertAlmostEqual(p.sum().item(), 1.)

    def test_reproducible_independent_generator(self):
        def draw():
            rng = torch.Generator().manual_seed(8)
            return [sample_next(self.logits, Sampling(1, 2), generator=rng)[0] for _ in range(32)]

        state = torch.get_rng_state()
        first = draw()
        self.assertEqual(first, draw())
        self.assertEqual(set(first), {1, 3})
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_invalid_settings_and_scores(self):
        for key, values in (("temperature", (-1, True, float("nan"), math.inf)),
                            ("top_k", (False, 0, -1, 1.5)),
                            ("top_p", (0, True, -0.1, 1.1, float("nan"), math.inf))):
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    Sampling(**{key: value})
        for scores in ([], torch.tensor([]), torch.ones(2, 1), torch.tensor([1]),
                       torch.tensor([0, math.inf]), torch.tensor([math.nan])):
            with self.assertRaises(ValueError):
                probabilities(scores, Sampling())
        with self.assertRaises(ValueError):
            sample_next(self.logits, Sampling(), generator=None)
