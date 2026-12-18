"""Exercise real CPU runs on a tiny local corpus, including dropout and recovery."""

from contextlib import redirect_stdout
import csv
from dataclasses import replace
from io import StringIO
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from nanollm.data import corpus
from nanollm.data.prepared import prepare
from nanollm.training.checkpoint import (capture_rng, load_checkpoint, restore_rng,
                                         save_checkpoint, seed_generators)
from nanollm.training.config import TrainingConfig
from nanollm.training.loop import train


class TrainingRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch("nanollm.training.records.source_status",
                                return_value={"commit": None, "dirty": None}))
        self.cfg = TrainingConfig.from_preset(
            max_steps=6, warmup_steps=2, context_length=4, batch_size=2,
            eval_batches=2, eval_interval=2, log_interval=1, checkpoint_interval=3,
            cpu_threads=1,
        )
        self.data = self.root / self.cfg.dataset_dir
        self.data.mkdir(parents=True)
        raw = b"abcdabaacb" * 18 + b"bbbacaaddc" * 2
        (self.data / "input.txt").write_bytes(raw)
        self.enterContext(patch.object(corpus, "SHA256", corpus.digest(raw)))
        corpus.acquire(self.data)
        self.report = prepare(self.data, "character")
        self.logs = self.root / self.cfg.output_dir / "trial"
        self.latest = self.root / "checkpoints/trial/latest.pt"

    def start(self, **kwargs):
        return train(self.cfg, run_id="trial", root=self.root, **kwargs)

    def resume(self, **kwargs):
        return train(root=self.root, resume=self.latest, **kwargs)

    def read_metrics(self):
        with (self.logs / "metrics.csv").open(newline="") as source:
            return list(csv.DictReader(source))

    def test_records_and_checkpoint_contents(self):
        summary = self.start()
        self.assertEqual(summary, json.loads((self.logs / "summary.json").read_bytes()))
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["completed_steps"], 6)
        self.assertEqual(summary["cumulative_training_tokens"], 48)
        self.assertGreater(summary["training_tokens_per_second"], 0)
        self.assertGreater(summary["elapsed_wall_time"], summary["elapsed_training_time"])
        rows = self.read_metrics()
        self.assertEqual([int(r["completed_steps"]) for r in rows], list(range(7)))
        self.assertEqual([int(r["completed_steps"]) for r in rows if r["validation_loss"]],
                         [0, 2, 4, 6])
        self.assertEqual(rows[0]["training_loss"], "")
        for i, row in enumerate(rows[1:], 1):
            self.assertEqual(int(row["cumulative_training_tokens"]), i * 8)
            self.assertTrue(math.isfinite(float(row["training_loss"])))
            self.assertGreater(float(row["gradient_norm"]), 0)
        state = load_checkpoint(self.latest)
        self.assertEqual(state["tokenizer_sha256"], self.report["tokenizer_sha256"])
        self.assertEqual(state["model_config"]["vocab_size"], 4)
        self.assertEqual(state["optimizer"]["param_groups"][0]["lr"], 0.0001)
        best = load_checkpoint(self.latest.with_name("best.pt"))
        self.assertEqual(best["completed_steps"], summary["best_step"])
        self.assertEqual(best["metrics"][-1]["validation_loss"], summary["best_validation_loss"])
        self.assertEqual(self.resume()["completed_steps"], 6)
        self.assertEqual(rows, self.read_metrics())

    def check_resume(self, dropout):
        self.cfg = replace(self.cfg, dropout=dropout)
        train(self.cfg, run_id="reference", root=self.root)
        full = load_checkpoint(self.root / "checkpoints/reference/latest.pt")
        self.assertEqual(self.start(stop_after=3)["status"], "paused")
        partial = load_checkpoint(self.latest)
        self.assertEqual(partial["scheduler"]["completed_steps"], 3)
        self.assertEqual(partial["optimizer"]["state"][0]["step"].item(), 3)
        with (self.logs / "metrics.csv").open("a") as log:
            log.write("4,stale\n5,stale\n")
        self.resume()
        resumed = load_checkpoint(self.latest)
        self.assertEqual(resumed["scheduler"], full["scheduler"])
        for key in ("model", "optimizer", "rng"):
            torch.testing.assert_close(resumed[key], full[key], rtol=0, atol=0)
        rows = self.read_metrics()
        self.assertEqual([int(r["completed_steps"]) for r in rows], list(range(7)))
        self.assertAlmostEqual(float(rows[4]["learning_rate"]), 0.00055)
        for row, expected in zip(resumed["metrics"], full["metrics"]):
            for key in ("training_loss", "learning_rate", "gradient_norm"):
                self.assertEqual(row[key], expected[key])
        self.assertEqual(resumed["metrics"][-1]["validation_loss"],
                         full["metrics"][-1]["validation_loss"])

    def test_uninterrupted_vs_resume(self):
        self.check_resume(0.0)

    def test_resume_with_dropout(self):
        self.check_resume(0.25)

    def test_resume_original_config_without_mlp_override(self):
        self.start(stop_after=3)
        # Emulate the original Phase 4 schema in a disposable fixture.
        state = load_checkpoint(self.latest)
        state["training_config"].pop("ffn_hidden_dim")
        original = state["segments"][0]["training_config"]
        original.pop("ffn_hidden_dim", None)
        config_path = self.logs / "config.json"
        config = json.loads(config_path.read_bytes())
        config["training_config"] = original
        config_path.write_text(json.dumps(config), encoding="utf-8")
        save_checkpoint(self.latest, state)
        self.resume()
        restored = load_checkpoint(self.latest)
        self.assertEqual(restored["completed_steps"], 6)
        self.assertIsNone(restored["training_config"]["ffn_hidden_dim"])
        self.assertGreater(restored["segments"][-1]["median_step_ms"], 0)

    def test_validation_frequency_does_not_change_training(self):
        self.start()
        train(replace(self.cfg, eval_interval=1), run_id="other", root=self.root)
        other = load_checkpoint(self.root / "checkpoints/other/latest.pt")
        first = load_checkpoint(self.latest)
        for key in ("model", "rng"):
            torch.testing.assert_close(first[key], other[key], rtol=0, atol=0)

    def test_random_streams_restore_next_draw(self):
        generators = seed_generators(42)

        def draw():
            return (random.random(), torch.rand(2),
                    *[torch.rand(2, generator=g) for g in generators.values()])

        draw()
        state = capture_rng(generators)
        expected = draw()
        restore_rng(state, generators)
        torch.testing.assert_close(draw(), expected, rtol=0, atol=0)

    def test_budget_stop_and_resume(self):
        self.cfg = replace(self.cfg, wall_time_seconds=1e-10)
        early = self.start()
        self.assertEqual((early["status"], early["completed_steps"]), ("budget", 0))
        self.assertEqual(self.resume(overrides={"wall_time_seconds": 60})["completed_steps"], 6)

    def test_interrupt_after_completed_step(self):
        polls = iter((False, False, True))
        result = self.start(stop_requested=lambda: next(polls))
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(load_checkpoint(self.latest)["completed_steps"], 2)
        self.assertEqual(self.resume()["completed_steps"], 6)

    def test_incompatible_resume(self):
        self.start(stop_after=2)
        for key in ("architecture", "tokenizer", "max_steps", "batch_size", "seed"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "overrides"):
                self.resume(overrides={key: None})
        valid = load_checkpoint(self.latest)
        for key, value in (("dataset_sha256", "bad"), ("tokenizer_sha256", "bad"),
                           ("split_sha256", {}), ("format_version", 100),
                           ("model_config", valid["model_config"] | {"vocab_size": 7}),
                           ("model_config", valid["model_config"] | {"feedforward": "gelu"}),
                           ("scheduler", {}), ("metrics", valid["metrics"] * 2)):
            save_checkpoint(self.latest, valid | {key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.resume()

    def test_corrupt_and_interrupted_save(self):
        self.start(stop_after=1)
        original = self.latest.read_bytes()
        with patch("torch.save", side_effect=OSError("disk full")), self.assertRaises(OSError):
            save_checkpoint(self.latest, {})
        self.assertEqual(self.latest.read_bytes(), original)
        self.assertEqual({p.name for p in self.latest.parent.iterdir()}, {"best.pt", "latest.pt"})
        self.latest.write_bytes(b"broken")
        with self.assertRaises(ValueError):
            self.resume()

    def test_repair_after_final_latest_before_best_or_reports(self):
        # Force a unique new best on the last update. Simulate a crash after
        # latest.pt was replaced, with earlier best and log contents on disk.
        with patch("nanollm.training.loop.evaluate", side_effect=[4.0, 3.0, 2.0, 1.0]):
            self.start(stop_after=2)
            best_path = self.latest.with_name("best.pt")
            old_best = best_path.read_bytes()
            self.resume()
        best_path.write_bytes(old_best)
        (self.logs / "metrics.csv").write_text("stale")
        (self.logs / "summary.json").write_text("{}")
        summary = self.resume()
        self.assertEqual(summary["best_step"], 6)
        self.assertEqual(summary, json.loads((self.logs / "summary.json").read_bytes()))
        self.assertEqual(len(self.read_metrics()), 7)
        recovered = load_checkpoint(best_path)
        self.assertEqual(recovered["completed_steps"], 6)
        self.assertEqual(len(recovered["segments"]), 2)
        self.assertEqual(recovered["best_validation_loss"], 1.0)

    def test_fresh_run_collision_and_invalid_path(self):
        self.start(stop_after=1)
        with self.assertRaises(FileExistsError):
            self.start()
        with self.assertRaises(ValueError):
            train(self.cfg, run_id="../escape", root=self.root)

    def test_baseline_bpe_and_short_validation(self):
        prepare(self.data, "bpe", target_size=260)
        self.cfg = replace(self.cfg, architecture="baseline", tokenizer="bpe")
        self.assertEqual(self.start(stop_after=1)["completed_steps"], 1)
        with self.assertRaisesRegex(ValueError, "Each split"):
            train(replace(self.cfg, context_length=32), root=self.root)
