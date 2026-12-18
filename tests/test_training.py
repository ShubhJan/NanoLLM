"""Offline checks of update math, devices and held-out evaluation."""

from dataclasses import asdict, replace
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanollm.model import ModelConfig, Transformer
from nanollm.training.config import TrainingConfig
from nanollm.training.steps import (evaluate, learning_rate, make_optimizer, perplexity,
                                    select_device, train_step, validation_batches)

CPU = torch.device("cpu")


class ConfigTests(unittest.TestCase):
    def test_presets_and_round_trip(self):
        for name, model, length, steps in (("local_debug", "debug", 64, 1000),
                                           ("cloud_nano", "nano", 128, 5000),
                                           ("cloud_small", "small", 256, 10000)):
            cfg = TrainingConfig.from_preset(name)
            self.assertEqual((cfg.model, cfg.context_length, cfg.max_steps), (model, length, steps))
            self.assertEqual(TrainingConfig(**json.loads(json.dumps(asdict(cfg)))), cfg)
            self.assertEqual(cfg.architecture, "modern")
            self.assertEqual(cfg.device, "cpu" if model == "debug" else "cuda")
            self.assertEqual(cfg.tokenizer, "character" if model == "debug" else "bpe")

    def test_invalid_settings(self):
        cfg = TrainingConfig.from_preset()
        for key, value in (("model", "unknown"), ("architecture", "unknown"),
                           ("context_length", 65), ("cpu_threads", 0), ("batch_size", True),
                           ("learning_rate", float("nan")), ("min_learning_rate", 0.1),
                           ("beta1", 1), ("beta2", -1), ("weight_decay", float("inf")),
                           ("seed", -1), ("gradient_clip", 0), ("eval_batches", 0),
                           ("log_interval", 0), ("checkpoint_interval", -1), ("device", "xpu"),
                           ("warmup_steps", 1000), ("dropout", 1), ("tokenizer", "other"),
                           ("dataset_dir", " "), ("wall_time_seconds", 0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replace(cfg, **{key: value})

    def test_device_selection(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(select_device("auto"), CPU)
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                select_device("cuda")
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(select_device("auto").type, "cuda")
            self.assertEqual(select_device("cpu"), CPU)

    def test_one_based_warmup_and_cosine(self):
        cfg = TrainingConfig.from_preset(max_steps=6, warmup_steps=2,
                                         learning_rate=1.0, min_learning_rate=0.2)
        for step, rate in ((1, 0.5), (2, 1), (3, 0.6 + 0.4 / math.sqrt(2)),
                           (4, 0.6), (6, 0.2)):
            self.assertAlmostEqual(learning_rate(cfg, step), rate)
        for invalid in (0, 7):
            with self.assertRaises(ValueError):
                learning_rate(cfg, invalid)
        cfg = replace(cfg, warmup_steps=0)
        self.assertEqual(learning_rate(cfg, 1), 1)
        self.assertEqual(learning_rate(cfg, 6), 0.2)
        self.assertEqual(learning_rate(replace(cfg, max_steps=1), 1), 1)


class StepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(8)
        self.generator = torch.Generator().manual_seed(7)
        self.cfg = TrainingConfig.from_preset(batch_size=2, context_length=4, eval_batches=3,
                                              max_steps=40, warmup_steps=2, learning_rate=0.01,
                                              gradient_clip=0.05)
        self.model = Transformer(ModelConfig(4, 16, 1, 2, 4, 32))
        self.optimizer = make_optimizer(self.model, self.cfg)
        # T+1 tokens leave exactly one possible window on every draw.
        self.tokens = torch.tensor([0, 1, 2, 3, 0])

    def update(self, step):
        return train_step(self.model, self.optimizer, self.tokens, self.generator,
                          self.cfg, step, CPU)

    def test_adamw_update_and_clipping(self):
        group, = self.optimizer.param_groups
        self.assertEqual(group["betas"], (0.9, 0.95))
        self.assertEqual(group["weight_decay"], 0.01)
        self.assertEqual(sum(p is self.model.lm_head.weight for p in group["params"]), 1)
        before = self.model.lm_head.weight.clone()
        loss, norm, rate = self.update(1)
        self.assertTrue(math.isfinite(loss))
        self.assertEqual(rate, 0.005)
        self.assertEqual(group["lr"], rate)
        self.assertFalse(torch.equal(before, self.model.lm_head.weight))
        self.assertGreater(norm, 0.05)
        gradients = torch.cat([p.grad.flatten() for p in self.model.parameters()])
        self.assertTrue(torch.isfinite(gradients).all())
        self.assertAlmostEqual(gradients.norm().item(), 0.05, places=5)

    def test_overfit_one_repeated_batch(self):
        initial, *_ = self.update(1)
        for step in range(2, 41):
            final, *_ = self.update(step)
        self.assertLess(final, initial * 0.25)

    def test_nonfinite_loss_aborts_before_update(self):
        for bad in (float("nan"), float("inf")):
            with patch.object(self.model, "forward", return_value=SimpleNamespace(
                    loss=torch.tensor(bad))), self.assertRaises(FloatingPointError):
                self.update(1)
        self.assertFalse(self.optimizer.state)

    def test_nonfinite_gradient_aborts_before_update(self):
        parameter = self.model.lm_head.weight
        before = parameter.clone()
        for bad in (float("nan"), float("inf")):
            with parameter.register_hook(lambda g: torch.full_like(g, bad)):
                with self.assertRaisesRegex(RuntimeError, "non-finite"):
                    self.update(1)
        self.assertTrue(torch.equal(before, parameter))
        self.assertFalse(self.optimizer.state)

    def test_fixed_validation_draws_and_independent_train_rng(self):
        saved = self.generator.get_state()
        val = torch.Generator().manual_seed(43)
        tokens = torch.arange(20) % 4
        first = validation_batches(tokens, self.cfg, val)
        second = validation_batches(tokens, self.cfg, val)
        self.assertEqual(len(first), 3)
        for (x, y), (x2, y2) in zip(first, second):
            self.assertTrue(torch.equal(x, x2) and torch.equal(y, y2))
        evaluate(self.model, first, CPU)
        self.assertTrue(torch.equal(self.generator.get_state(), saved))

    def test_validation_weights_mode_and_gradients(self):
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        batches = validation_batches(self.tokens, self.cfg, self.generator)
        for training in (True, False):
            self.model.train(training)
            self.assertTrue(math.isfinite(evaluate(self.model, batches, CPU)))
            self.assertEqual(self.model.training, training)
        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_token_weighting_and_perplexity(self):
        def fake_forward(x, y):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(self.model.training)
            return SimpleNamespace(loss=y.float().mean())

        short, long = torch.tensor([[1]]), torch.tensor([[3, 3, 3]])
        with patch.object(self.model, "forward", side_effect=fake_forward):
            mean = evaluate(self.model, [(short, short), (long, long)], CPU)
        self.assertEqual(mean, 2.5)
        self.assertAlmostEqual(perplexity(math.log(65)), 65)
        self.assertEqual(perplexity(1000), math.inf)

    def test_validation_failure_restores_mode(self):
        with self.assertRaises(ValueError):
            evaluate(self.model, [], CPU)
        self.assertTrue(self.model.training)
