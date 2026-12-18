"""Preset dimensions and tokenizer-derived vocabularies without a live corpus."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from nanollm.model import ModelConfig
from nanollm.tokenization import ByteBPE, CharacterTokenizer


class ConfigTests(unittest.TestCase):
    def test_saved_vocabularies_and_preset_dimensions(self):
        expected = {
            "debug": (64, 2, 4, 64, 128, 16),
            "nano": (128, 4, 4, 128, 384, 32),
            "small": (256, 6, 8, 256, 768, 32),
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            for tokenizer, size in ((CharacterTokenizer(), 2), (ByteBPE(512), 257)):
                tokenizer.train("abab")
                tokenizer.save(path)
                saved = type(tokenizer).load(path)
                for name, dimensions in expected.items():
                    with self.subTest(name=name, size=size):
                        config = ModelConfig.from_preset(name, saved)
                        self.assertEqual(config.vocab_size, size)
                        self.assertEqual(
                            (config.d_model, config.n_layers, config.n_heads,
                             config.context_length, config.ffn_hidden_dim, config.head_dim),
                            dimensions,
                        )

    def test_switches_and_unknown_preset(self):
        config = ModelConfig.from_preset("debug", ByteBPE(), bias=False,
                                         tie_weights=False, dropout=0.25)
        self.assertEqual((config.bias, config.tie_weights, config.dropout), (False, False, 0.25))
        with self.assertRaisesRegex(ValueError, "Unknown preset"):
            ModelConfig.from_preset("absent", ByteBPE())

    def test_invalid_dimensions_and_flags(self):
        config = ModelConfig.from_preset("debug", ByteBPE())
        for field in ("vocab_size", "d_model", "n_layers", "n_heads",
                      "context_length", "ffn_hidden_dim"):
            for value in (0, -1, 2.5, True):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    replace(config, **{field: value})
        with self.assertRaisesRegex(ValueError, "divisible"):
            replace(config, n_heads=3)
        for value in (-0.1, 1, float("nan"), False, "0"):
            with self.assertRaises(ValueError):
                replace(config, dropout=value)
        for field in ("bias", "tie_weights"):
            with self.assertRaises(ValueError):
                replace(config, **{field: 1})
