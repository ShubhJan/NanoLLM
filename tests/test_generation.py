"""One-request decoding and window-boundary checks on CPU."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanollm.inference.generation import generate
from nanollm.inference.sampling import Sampling
from nanollm.model import ModelConfig, Transformer
from nanollm.tokenization import ByteBPE, CharacterTokenizer

GREEDY = Sampling(0)


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(12)
        self.tok = CharacterTokenizer()
        self.tok.train("abcdefg")
        self.cfg = ModelConfig(7, 8, 2, 2, 6, 12)
        self.model = Transformer(self.cfg).eval()

    def test_final_position_and_shifted_windows_by_hand(self):
        seen = []

        def predict(ids):
            self.assertFalse(torch.is_grad_enabled())
            seen.append(ids[0].tolist())
            # Predict a at all earlier positions and e, f, g at the last.
            logits = torch.zeros(1, ids.size(1), 7)
            logits[:, :, 0] = 1
            logits[0, -1, 3 + len(seen)] = 2
            return SimpleNamespace(logits=logits)

        with patch.object(self.model, "forward", side_effect=predict):
            result = generate(self.model, self.tok, "abcd", sampling=GREEDY,
                              max_new_tokens=3, diagnostics=True)
        self.assertEqual(seen, [[0, 1, 2, 3], [0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5]])
        self.assertEqual(result.prompt, "abcd")
        self.assertEqual(result.generated_ids, [4, 5, 6])
        self.assertEqual(result.continuation, "efg")
        self.assertEqual(result.probabilities, [1, 1, 1])

    def test_long_prompt_keeps_original_and_rebuilds_each_shift(self):
        ids = list(range(7)) + [0]
        for cached in (False, True):
            name = "forward_cached" if cached else "forward"
            with patch.object(self.model, name, wraps=getattr(self.model, name)) as calls:
                result = generate(self.model, self.tok, ids, use_cache=cached,
                                  sampling=GREEDY, max_new_tokens=3)
            self.assertEqual(result.prompt, "abcdefga")
            self.assertEqual(result.prompt_ids, ids)
            self.assertEqual(result.truncated_prompt_tokens, 2)
            self.assertEqual(result.cache_rebuilds, 2 if cached else 0)
            self.assertEqual(len(calls.call_args_list), 3)
            for i, call in enumerate(calls.call_args_list):
                self.assertEqual(call.args[0].tolist(), [(ids + result.generated_ids[:i])[-6:]])

    def test_greedy_both_variants_across_boundary(self):
        modern = replace(self.cfg, normalization="rmsnorm", feedforward="swiglu",
                         position_encoding="rope")
        for cfg in (self.cfg, modern):
            model = Transformer(cfg).eval()
            exact = generate(model, self.tok, "abc", sampling=GREEDY, max_new_tokens=10)
            # Exclude argmax ties on every reference prefix.
            for i in range(10):
                window = (exact.prompt_ids + exact.generated_ids[:i])[-6:]
                scores = model(torch.tensor([window])).logits[0, -1].topk(2).values
                self.assertGreater((scores[0] - scores[1]).item(), 1e-6)
            with patch.object(model, "forward_cached", wraps=model.forward_cached) as calls:
                cached = generate(model, self.tok, "abc", use_cache=True, sampling=GREEDY,
                                  max_new_tokens=10, seed=99)
            self.assertEqual(cached.generated_ids, exact.generated_ids)
            self.assertEqual([c.args[0].size(1) for c in calls.call_args_list],
                             [3, 1, 1, 1, 6, 6, 6, 6, 6, 6])
            self.assertEqual(cached.cache_rebuilds, 6)
            self.assertEqual(cached.peak_cache_bytes, 2 * 2 * 6 * 8 * 4)
            self.assertEqual(exact.peak_cache_bytes, 0)

    def test_seeded_sampling_and_independent_requests(self):
        def sample(prompt):
            return generate(self.model, self.tok, prompt, max_new_tokens=17, seed=7,
                            sampling=Sampling(0.8, 5, 0.9), use_cache=True, diagnostics=True)

        first = sample("ace")
        sample("bbb")
        second = sample("ace")
        self.assertEqual(first.generated_ids, second.generated_ids)
        self.assertEqual(len(first.probabilities), 17)
        self.assertTrue(all(0 < p <= 1 for p in first.probabilities))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def scripted(self, tokenizer, ids, stops):
        model = Transformer(replace(self.cfg, vocab_size=tokenizer.vocab_size)).eval()
        predictions = iter(ids)

        def predict(x):
            logits = torch.zeros(1, x.size(1), tokenizer.vocab_size)
            logits[0, -1, next(predictions)] = 10
            return SimpleNamespace(logits=logits)

        with patch.object(model, "forward", side_effect=predict):
            return generate(model, tokenizer, "ab", max_new_tokens=len(ids),
                            sampling=GREEDY, stop_strings=stops)

    def test_stop_matches_only_continuation_and_keeps_delimiter(self):
        result = self.scripted(self.tok, [2, 0, 1, 3], ["ab", "de"])
        self.assertEqual(result.matched_stop, "ab")
        self.assertEqual(result.continuation, "cab")
        self.assertEqual(result.generated_ids, [2, 0, 1])

    def test_bpe_incomplete_and_invalid_utf8(self):
        tok = ByteBPE()
        result = self.scripted(tok, [195, 169, 255, 0], ["\ufffd"])
        self.assertEqual(result.generated_ids, [195, 169, 255])
        self.assertEqual(result.continuation, "é\ufffd")
        self.assertEqual(self.scripted(tok, [195, 169, 240], []).continuation, "é\ufffd")
        self.assertEqual(self.scripted(tok, [195, 169, 97], ["é"]).generated_ids, [195, 169])

    def test_zero_budget_and_invalid_inputs(self):
        result = generate(self.model, self.tok, "a", max_new_tokens=0, use_cache=True)
        self.assertEqual((result.generated_ids, result.continuation, result.peak_cache_bytes),
                         ([], "", 0))
        for prompt in ("", [], "?", [7], [False], None):
            with self.subTest(prompt=prompt), self.assertRaises((TypeError, ValueError)):
                generate(self.model, self.tok, prompt)
        for kwargs in (dict(seed=True), dict(max_new_tokens=-1), dict(max_new_tokens=1.5),
                       dict(stop_strings="a"), dict(stop_strings=[""]), dict(use_cache=3)):
            with self.assertRaises(ValueError):
                generate(self.model, self.tok, "ab", **kwargs)
        with self.assertRaises(ValueError):
            generate(self.model.train(), self.tok, "ab")
