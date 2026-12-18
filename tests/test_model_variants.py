"""Exercise the same decoder with modern, legacy and mixed component choices."""

from dataclasses import asdict, replace
from io import BytesIO
from itertools import product
import json
import unittest

import torch
from torch import nn

from nanollm.model import ModelConfig, Transformer
from nanollm.model.feedforward import FeedForward, SwiGLU
from nanollm.model.normalization import RMSNorm
from nanollm.tokenization import CharacterTokenizer


class VariantTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.tokenizer = CharacterTokenizer()
        self.tokenizer.train("abcdefg")
        self.base = ModelConfig(7, 8, 2, 2, 6, 12)
        self.modern = replace(self.base, position_encoding="rope", normalization="rmsnorm",
                              feedforward="swiglu")
        self.x = torch.tensor([[0, 2, 1, 5], [6, 3, 2, 4]])
        self.y = torch.tensor([[2, 1, 5, 0], [3, 2, 4, 1]])

    def test_named_variants_and_component_overrides(self):
        for size in ("debug", "nano", "small"):
            baseline = ModelConfig.from_preset(size, self.tokenizer)
            modern = ModelConfig.from_preset(size, self.tokenizer, variant="modern")
            self.assertEqual(ModelConfig.from_preset(size, self.tokenizer, variant="baseline"),
                             baseline)
            self.assertEqual(modern, replace(baseline, position_encoding="rope",
                                             normalization="rmsnorm", feedforward="swiglu"))
            custom = ModelConfig.from_preset(size, self.tokenizer, variant="modern",
                                             feedforward="gelu", norm_eps=0.001, rope_theta=500)
            self.assertEqual(custom, replace(modern, feedforward="gelu",
                                              norm_eps=0.001, rope_theta=500))

    def test_invalid_architecture_options(self):
        for name in ("position_encoding", "normalization", "feedforward"):
            for value in (None, "invalid", False):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    replace(self.base, **{name: value})
        for name in ("norm_eps", "rope_theta"):
            for value in (True, 0, -1, float("inf"), float("nan"), "1"):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    replace(self.modern, **{name: value})
        with self.assertRaises(ValueError):
            ModelConfig.from_preset("debug", self.tokenizer, variant="other")
        odd = replace(self.base, d_model=6)
        self.assertEqual(odd.head_dim, 3)
        with self.assertRaisesRegex(ValueError, "even"):
            replace(odd, position_encoding="rope")

    def test_phase2_seeded_baseline_regression(self):
        # Captured before adding variant selection, using seed 17 and torch CPU 2.14.1.
        legacy = dict(vocab_size=7, d_model=8, n_layers=2, n_heads=2,
                      context_length=6, ffn_hidden_dim=12)
        model = Transformer(ModelConfig(**legacy)).eval()
        result = model(self.x, (self.x + 1) % 7)
        expected = torch.tensor([0.15021244, 0.07074134, 0.05151012, 0.08911486,
                                 0.04072396, -0.01463951, 0.03476421])
        torch.testing.assert_close(result.logits[0, 0], expected, atol=1e-6, rtol=1e-5)
        self.assertAlmostEqual(result.loss.item(), 1.92311502, places=5)
        self.assertEqual(model.num_parameters(), 1184)

    def test_all_eight_component_combinations(self):
        for pos, norm, ff in product(("learned", "rope"), ("layernorm", "rmsnorm"),
                                     ("gelu", "swiglu")):
            with self.subTest(pos=pos, norm=norm, ff=ff):
                cfg = replace(self.base, position_encoding=pos, normalization=norm,
                              feedforward=ff, norm_eps=0.001)
                model = Transformer(cfg).eval()
                self.assertEqual(model.position_embedding is None, pos == "rope")
                norm_cls = RMSNorm if norm == "rmsnorm" else nn.LayerNorm
                self.assertIsInstance(model.final_norm, norm_cls)
                self.assertEqual(model.final_norm.eps, 0.001)
                for block in model.blocks:
                    self.assertIsInstance(block.attention_norm, norm_cls)
                    self.assertIsInstance(block.mlp_norm, norm_cls)
                    self.assertIsInstance(block.mlp, SwiGLU if ff == "swiglu" else FeedForward)
                    self.assertEqual(block.attention.rope is not None, pos == "rope")
                output = model(self.x, self.y)
                self.assertEqual(output.logits.shape, (2, 4, 7))
                self.assertEqual(output.loss.shape, ())
                self.assertTrue(torch.isfinite(output.loss))
                # Original toy model, less C*D and/or (2L+1)*D, plus L*(D+1)*F.
                total = 1184 - 48*(pos == "rope") - 40*(norm == "rmsnorm") + 216*(ff == "swiglu")
                self.assertEqual(model.num_parameters(), total)

    def test_modern_causality_snapshots_and_deterministic_eval(self):
        model = Transformer(replace(self.modern, dropout=0.5)).eval()
        result = model(self.x, self.y, return_attentions=True)
        self.assertTrue(torch.equal(result.logits, model(self.x).logits))
        self.assertEqual(len(result.attentions), 2)
        for weights in result.attentions:
            self.assertEqual(weights.shape, (2, 2, 4, 4))
            self.assertFalse(weights.requires_grad)
            self.assertEqual(weights.triu(1).count_nonzero().item(), 0)
        changed = self.x.clone()
        changed[:, 2:] = (changed[:, 2:] + 1) % 7
        other = model(changed).logits
        self.assertTrue(torch.equal(result.logits[:, :2], other[:, :2]))
        self.assertFalse(torch.equal(result.logits[:, 2:], other[:, 2:]))

    def test_offset_and_context_bounds(self):
        model = Transformer(self.modern).eval()
        # A common offset does not change relative positions in a full RoPE window.
        original = model(self.x).logits
        offsets = []
        # Invariance alone would also pass if a block silently dropped the offset.
        def record_offset(module, args, kwargs):
            offsets.append(kwargs["offset"])

        for block in model.blocks:
            hook = block.attention.rope.register_forward_pre_hook(record_offset, with_kwargs=True)
            self.addCleanup(hook.remove)
        torch.testing.assert_close(original, model(self.x, position_offset=2).logits)
        self.assertEqual(offsets, [2, 2, 2, 2])  # Q and K in both layers.
        learned = Transformer(self.base).eval()
        self.assertFalse(torch.equal(learned(self.x).logits, learned(self.x, position_offset=2).logits))
        for decoder in (model, learned):
            for offset in (3, -1, False, 0.5):
                with self.assertRaises(ValueError):
                    decoder(self.x, position_offset=offset)

    def test_modern_gradients_loss_and_optimizer(self):
        model = Transformer(self.modern)
        self.assertIs(model.token_embedding.weight, model.lm_head.weight)
        self.assertEqual(model.num_parameters(), 1312)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        out = model(self.x, self.y)
        logits = out.logits.detach().double()
        selected = logits.gather(-1, self.y.unsqueeze(-1)).squeeze(-1)
        expected = (logits.logsumexp(-1) - selected).mean()
        self.assertAlmostEqual(out.loss.item(), expected.item(), places=6)
        out.loss.backward()
        for name, p in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
        table = model.token_embedding.weight
        before = table.detach().clone()
        expected_table = before - 0.01 * table.grad
        optimizer.step()
        self.assertFalse(torch.equal(before, table))
        torch.testing.assert_close(table, expected_table)

    def test_modern_untied_bias_free_count(self):
        model = Transformer(replace(self.modern, bias=False, tie_weights=False))
        self.assertIsNot(model.lm_head.weight, model.token_embedding.weight)
        self.assertFalse(any(k.endswith("bias") for k, _ in model.named_parameters()))
        self.assertEqual(model.num_parameters(), 1240)

    def test_config_and_state_round_trip(self):
        for config in (self.modern, replace(self.modern, normalization="layernorm",
                                            rope_theta=2000, norm_eps=1e-4, dropout=0.3)):
            data = json.dumps(asdict(config))
            restored_config = ModelConfig(**json.loads(data))
            self.assertEqual(restored_config, config)
            model = Transformer(config).eval()
            state = model.state_dict()
            self.assertFalse(any("position_embedding" in k or "rope." in k for k in state))
            stream = BytesIO()
            torch.save(state, stream)
            stream.seek(0)
            restored = Transformer(restored_config).eval()
            restored.load_state_dict(torch.load(stream, weights_only=True))
            self.assertIs(restored.lm_head.weight, restored.token_embedding.weight)
            self.assertTrue(torch.equal(model(self.x).logits, restored(self.x).logits))
