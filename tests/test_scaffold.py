"""Phase 0 checks for package layout and planned dimensions."""

import importlib
from pathlib import Path
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ScaffoldTests(unittest.TestCase):
    def test_packages_import_from_checkout(self):
        for name in ("", "tokenization", "data", "model", "training", "inference", "evaluation"):
            with self.subTest(package=name):
                module = importlib.import_module(f"nanollm.{name}" if name else "nanollm")
                self.assertEqual(
                    Path(module.__file__).resolve(),
                    ROOT / "nanollm" / name / "__init__.py",
                )

    def test_preset_dimensions(self):
        with (ROOT / "configs" / "presets.toml").open("rb") as source:
            presets = tomllib.load(source)
        self.assertEqual(set(presets), {"debug", "nano", "small"})
        fields = {"d_model", "n_layers", "n_heads", "context_length", "ffn_hidden_dim"}
        for name, preset in presets.items():
            with self.subTest(preset=name):
                self.assertEqual(set(preset), fields)
                for value in preset.values():
                    self.assertIs(type(value), int)
                    self.assertGreater(value, 0)
                head_width, remainder = divmod(preset["d_model"], preset["n_heads"])
                self.assertEqual(remainder, 0, "Heads must have equal width")
                self.assertEqual(head_width % 2, 0, "Full-head RoPE needs coordinate pairs")
