"""Reconstruct Phase 4 fixtures with no input.txt, token streams or optimizer."""

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from nanollm.data.corpus import digest
from nanollm.inference.loader import load_inference
from nanollm.inference.bundle import export_bundle, checksum
from nanollm.model import ModelConfig, Transformer
from nanollm.tokenization import ByteBPE, CharacterTokenizer
from nanollm.training.checkpoint import SCHEDULE, VERSION, save_checkpoint
from nanollm.training.config import TrainingConfig


class LoaderTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.path = root / "best.pt"
        self.json = root / "tokenizer.json"

    def fixture(self, variant="modern", kind="character", tied=True):
        tok = CharacterTokenizer() if kind == "character" else ByteBPE(257)
        tok.train("ababa")
        tok.save(self.json)
        cfg = ModelConfig.from_preset("debug", tok, variant=variant, tie_weights=tied)
        torch.manual_seed(55)
        model = Transformer(cfg).float().eval()
        train = asdict(TrainingConfig.from_preset(architecture=variant, tokenizer=kind,
                                                  dataset_dir=str(self.path.parent / "missing")))
        state = {
            "format_version": VERSION, "training_config": train, "model_config": asdict(cfg),
            "model": model.state_dict(), "optimizer": {}, "rng": {}, "run_id": "test",
            "dataset_sha256": "unused", "tokenizer_sha256": digest(self.json.read_bytes()),
            "split_sha256": {}, "completed_steps": 0, "best_validation_loss": 2.0,
            "scheduler": {"name": SCHEDULE, "completed_steps": 0},
            "segments": [{"training_config": train, "end_step": 0}],
            "metrics": [{"completed_steps": 0, "cumulative_training_tokens": 0,
                         "validation_loss": 2.0}],
        }
        save_checkpoint(self.path, state)
        return model, state

    def test_both_variants_strict_reconstruction_and_tying(self):
        for variant, kind, tied in (("modern", "character", True), ("baseline", "bpe", False)):
            model, _ = self.fixture(variant, kind, tied)
            with patch("torch.optim.AdamW", side_effect=AssertionError), \
                    patch("torch.load", wraps=torch.load) as restricted:
                loaded = load_inference(self.path, self.json)
            self.assertTrue(restricted.call_args.kwargs["weights_only"])
            self.assertFalse(loaded.model.training)
            self.assertEqual(loaded.tokenizer.kind, kind)
            self.assertEqual(loaded.model.config, model.config)
            self.assertEqual(loaded.model.lm_head.weight is loaded.model.token_embedding.weight, tied)
            x = torch.tensor([[0, 1, 0, 1]])
            self.assertTrue(torch.equal(loaded.model(x).logits, model(x).logits))

    def bundle(self):
        model, state = self.fixture(kind="bpe")
        state.update(dataset_sha256=digest(b"fixture"),
                     split_sha256={"train": digest(b"ab"), "validation": digest(b"ba")})
        save_checkpoint(self.path, state)
        folder = self.path.parent / "portable"
        manifest_hash = export_bundle(self.path, folder, self.json)
        self.assertEqual(manifest_hash, checksum(folder / "manifest.json"))
        return model, folder

    def test_portable_bundle_has_no_training_state_or_private_paths(self):
        model, folder = self.bundle()
        self.assertEqual({p.name for p in folder.iterdir()},
                         {"config.json", "tokenizer.json", "weights.pt", "manifest.json"})
        config = json.loads((folder / "config.json").read_bytes())
        self.assertNotIn("checkpoint", config)
        self.assertNotIn("training_config", config)
        weights = torch.load(folder / "weights.pt", weights_only=True)
        self.assertEqual(weights.keys(), model.state_dict().keys())
        self.assertTrue(all(torch.is_tensor(t) for t in weights.values()))
        self.path.unlink()
        self.json.unlink()
        with patch("torch.load", wraps=torch.load) as load:
            restored = load_inference(folder)
            self.assertTrue(load.call_args.kwargs["weights_only"])
        x = torch.tensor([[97, 98, 256]])
        self.assertTrue(torch.equal(restored.model(x).logits, model(x).logits))
        self.assertFalse(restored.model.training)

    def test_bundle_rejects_corruption_before_deserialization(self):
        _, folder = self.bundle()
        for name in ("config.json", "tokenizer.json", "weights.pt"):
            path = folder / name
            data = path.read_bytes()
            path.write_bytes(data + b"!")
            with patch("torch.load", side_effect=AssertionError), self.assertRaisesRegex(ValueError, "SHA-256"):
                load_inference(folder)
            path.write_bytes(data)

    def test_bundle_rejects_extra_files_overrides_and_overwrite(self):
        _, folder = self.bundle()
        with self.assertRaises(FileExistsError):
            export_bundle(self.path, folder, self.json)
        with self.assertRaisesRegex(ValueError, "own tokenizer"):
            load_inference(folder, self.json)
        (folder / "extra.txt").write_text("unexpected")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            load_inference(folder)

    def test_bundle_checks_tokenizer_identity_even_with_updated_manifest(self):
        _, folder = self.bundle()
        manifest = json.loads((folder / "manifest.json").read_bytes())
        tok = ByteBPE(257)
        tok.train("cdcdc")
        tok.save(folder / "tokenizer.json")
        manifest["sha256"]["tokenizer.json"] = checksum(folder / "tokenizer.json")
        (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "metadata"):
            load_inference(folder)

    def test_mismatched_tokenizer_and_vocabulary(self):
        _, state = self.fixture()
        tok = CharacterTokenizer()
        tok.train("cd")
        tok.save(self.json)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_inference(self.path, self.json)
        tok.train("abc")
        tok.save(self.json)
        state["tokenizer_sha256"] = digest(self.json.read_bytes())
        save_checkpoint(self.path, state)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            load_inference(self.path, self.json)

    def test_corruption_and_incompatible_model(self):
        _, state = self.fixture()
        weights = state["model"]
        for bad in ({"format_version": -1}, {"model": dict(weights, extra=torch.zeros(1))},
                    {"model": weights | {"lm_head.weight": weights["lm_head.weight"] + 1}},
                    {"model": weights | {"final_norm.weight": torch.tensor([float("nan")])}},
                    {"model_config": state["model_config"] | {"position_encoding": "learned"}}):
            save_checkpoint(self.path, state | bad)
            with self.assertRaises(ValueError):
                load_inference(self.path, self.json)
        self.path.write_bytes(b"broken")
        with self.assertRaises(ValueError):
            load_inference(self.path, self.json)
