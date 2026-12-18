"""Independent loss, coverage and byte-denominator checks."""

import math
import unittest
from types import SimpleNamespace

import torch

from nanollm.evaluation.validation import coverage, evaluate_stream, score_metrics, target_windows
from nanollm.tokenization import ByteBPE, CharacterTokenizer


class Uniform(torch.nn.Module):
    def __init__(self, size=4, context=4):
        super().__init__()
        self.config = SimpleNamespace(context_length=context, vocab_size=size)
        self.token_embedding = torch.nn.Embedding(size, 2)
        self.calls = []

    def forward(self, x):
        self.calls.append((self.training, torch.is_grad_enabled(), x.tolist()))
        return SimpleNamespace(logits=torch.zeros(*x.shape, self.config.vocab_size))


class ValidationTests(unittest.TestCase):
    def test_metrics_and_overflow(self):
        result = score_metrics(math.log(4) * 3, 3, 6)
        self.assertAlmostEqual(result["perplexity"], 4)
        self.assertAlmostEqual(result["bits_per_byte"], 1)
        self.assertEqual(score_metrics(1000, 1, 1)["perplexity"], "inf")
        for bad in ((1, 0, 2), (1, 3, 0), (float("nan"), 1, 1)):
            with self.assertRaises(ValueError):
                score_metrics(*bad)

    def test_exact_targets_including_short_tail(self):
        self.assertEqual(list(target_windows(10, 4, 2)),
                         [(0, 1, 5), (2, 5, 7), (4, 7, 9), (5, 9, 10)])
        for n in (2, 4, 5, 7, 18):
            for stride in (1, 2, 4):
                for first in (1, n - 1):
                    windows = list(target_windows(n, 4, stride, first))
                    seen = [i for _, lo, hi in windows for i in range(lo, hi)]
                    self.assertEqual(seen, list(range(first, n)))
                    self.assertTrue(all(a < lo < hi and hi - 1 - a <= 4 for a, lo, hi in windows))
        for args in ((1, 4, 1), (5, 4, 5), (5, 4, 0), (5, 4, 1, 0)):
            with self.assertRaises(ValueError):
                list(target_windows(*args))

    def test_utf8_bytes_and_mode_restoration(self):
        tok = CharacterTokenizer()
        tok.train("aé猫😀")
        ids = torch.tensor(tok.encode("aé猫😀"))
        model = Uniform()
        for mode in (True, False):
            model.train(mode)
            row = evaluate_stream(model, ids, tok)
            self.assertEqual((row["evaluated_tokens"], row["scored_bytes"]), (3, 9))
            self.assertAlmostEqual(row["bits_per_byte"], 6 / 9, places=6)
            self.assertEqual(row["excluded_bytes"], 1)
            self.assertEqual(model.training, mode)
            self.assertEqual(model.calls[-1][:2], (False, False))
            self.assertGreater(row["tokens_per_second"], 0)

    def test_cross_tokenizer_coverage_and_partial_byte_tokens(self):
        chars = CharacterTokenizer()
        chars.train("abé")
        bpe = ByteBPE(257)
        bpe.train("ababab")
        stream = torch.tensor(bpe.encode("abéab"))
        self.assertEqual(stream.tolist(), [256, 195, 169, 256])
        self.assertEqual(coverage(stream, bpe)["scored_bytes"], 4)
        # A partial UTF-8 code point still contributes exactly its encoded bytes.
        self.assertEqual(coverage(stream, bpe, 3)["scored_bytes"], 3)
        char_stream = torch.tensor(chars.encode("abéab"))
        self.assertEqual(coverage(stream, bpe)["scored_sha256"],
                         coverage(char_stream, chars, 2)["scored_sha256"])
        for start in (0, 1, 6):
            with self.assertRaises(ValueError):
                coverage(stream, bpe, start)

    def test_loss_uses_each_next_id_once_with_overlap(self):
        # Fixed transition logits give probability 3/4 to repeating the input.
        class Repeat(Uniform):
            def forward(self, x):
                logits = torch.nn.functional.one_hot(x, 2).float() * math.log(3)
                return SimpleNamespace(logits=logits)

        tok = CharacterTokenizer()
        tok.train("ab")
        ids = torch.tensor([0, 0, 1, 1, 1, 0, 1, 1, 0, 1])
        before = ids.clone()
        for stride in (1, 2, 4):
            row = evaluate_stream(Repeat(2), ids, tok, batch_size=2, stride=stride, start_byte=2)
            # Indices 2..9 contain 3 repeats and 5 transitions.
            self.assertAlmostEqual(row["total_nll_nats"], 3*math.log(4/3) + 5*math.log(4), places=5)
            self.assertEqual(row["evaluated_tokens"], 8)
        self.assertTrue(torch.equal(ids, before))

    def test_failure_restores_mode(self):
        tok = CharacterTokenizer()
        tok.train("abcd")
        model = Uniform()
        def fail(*_):
            raise RuntimeError("fixture failure")
        model.register_forward_pre_hook(fail)
        with self.assertRaisesRegex(RuntimeError, "fixture"):
            evaluate_stream(model, torch.arange(4), tok)
        self.assertTrue(model.training)
