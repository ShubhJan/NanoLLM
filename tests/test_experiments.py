"""Small offline checks of benchmark summaries, controls and persisted evidence."""

from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from nanollm.evaluation.benchmark import benchmark_inference, cache_bytes, timings
from nanollm.evaluation.experiments import debug_plan, training_exposure, validation_digest
from nanollm.evaluation.records import save_result
from nanollm.inference.cache import KVCache
from nanollm.model import ModelConfig, Transformer
from nanollm.tokenization import CharacterTokenizer


class ExperimentTests(unittest.TestCase):
    def test_nearest_rank_and_aggregate_rates(self):
        row = timings([3., 1., 2., 2.], 100)
        self.assertEqual(row["mean_ms"], 2000)
        self.assertEqual(row["median_ms"], 2000)
        self.assertEqual(row["tokens_per_second"], 50)
        self.assertEqual(row["p95_ms"], 3000)
        self.assertEqual(timings(list(range(1, 21)), 1)["p95_ms"], 19000)
        for durations in ([], [0], [-1], [float("inf")]):
            with self.assertRaises(ValueError):
                timings(durations, 1)

    def test_cache_formula_and_rebuilds(self):
        model = Transformer(ModelConfig(4, 8, 2, 2, 4, 16)).eval()
        self.assertEqual(cache_bytes(model.config, 4, batch_size=2), 1024)
        cache = KVCache(2)
        model.forward_cached(torch.zeros(2, 4, dtype=torch.long), cache)
        self.assertEqual(cache.nbytes, 1024)
        with self.assertRaises(ValueError):
            cache_bytes(model.config, 5)
        tok = CharacterTokenizer()
        tok.train("abcd")
        case = benchmark_inference(SimpleNamespace(model=model, tokenizer=tok), "ab", 5, 1, 2)
        self.assertTrue(case["all_ids_match"])
        for mode in ("cached", "uncached"):
            row = case["modes"][mode]
            self.assertEqual(len(row["trials"]), 2)
            for trial in row["trials"]:
                self.assertEqual(trial["cache_rebuilds"], 2 if mode == "cached" else 0)
                self.assertEqual(trial["live_kv_bytes"], row["theoretical_kv_bytes"])
                self.assertGreaterEqual(trial["first_token_seconds"], trial["prefill_seconds"])
                self.assertGreater(trial["duration_seconds"], trial["first_token_seconds"])

    def test_fixed_controls_and_replay(self):
        plan = debug_plan(1000, matched=True, bpe=True)
        self.assertEqual(plan, debug_plan(1000, matched=True, bpe=True))
        cfg = plan["modern"]
        self.assertEqual(replace(plan["baseline"], architecture="modern"), cfg)
        self.assertEqual(replace(plan["matched"], ffn_hidden_dim=None), cfg)
        self.assertEqual(replace(plan["debug-bpe"], tokenizer="character"), cfg)
        stream = torch.arange(200)
        self.assertEqual(validation_digest(stream, cfg), validation_digest(stream, plan["baseline"]))
        self.assertNotEqual(validation_digest(stream, cfg), validation_digest(stream, replace(cfg, seed=1)))
        tok = CharacterTokenizer()
        tok.train("a" * 10)
        self.assertEqual(plan["matched"].model_config(tok).ffn_hidden_dim, 96)

    def test_invalid_budgets(self):
        for kwargs in (dict(steps=False), dict(steps=0), dict(threads=0), dict(seed=-1)):
            with self.assertRaises(ValueError):
                debug_plan(**kwargs)
        with self.assertRaises(ValueError):
            replace(debug_plan()["modern"], ffn_hidden_dim=0)
        self.assertEqual(debug_plan(1)["modern"].warmup_steps, 0)

    def test_target_bytes_count_repeated_draws(self):
        tok = CharacterTokenizer()
        tok.train("aé😀")
        cfg = replace(debug_plan()["modern"], batch_size=3, context_length=2)
        total, _ = training_exposure(torch.tensor(tok.encode("aé😀")), tok, cfg, 2)
        self.assertEqual(total, 3 * 2 * (2 + 4))

    def test_serialization_preserves_original(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trial.json"
            expected = asdict(debug_plan()["baseline"])
            save_result(path, expected)
            with self.assertRaises(ValueError):
                save_result(path, {"overwrite": True})
            self.assertEqual(json.loads(path.read_bytes()), expected)
            invalid = path.with_name("invalid.json")
            with self.assertRaises(ValueError):
                save_result(invalid, {"loss": float("nan")})
            self.assertFalse(invalid.exists())
