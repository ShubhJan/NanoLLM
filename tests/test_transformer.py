"""Deterministic decoder tests with small, independent numerical fixtures."""

from dataclasses import replace
from io import BytesIO
import math
import unittest

import torch

from nanollm.data.batches import batch
from nanollm.model import ModelConfig, Transformer
from nanollm.model.feedforward import FeedForward


class TransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.config = ModelConfig(vocab_size=7, d_model=8, n_layers=2, n_heads=2,
                                  context_length=6, ffn_hidden_dim=12)
        self.model = Transformer(self.config)
        self.ids = torch.tensor([[0, 2, 1, 5], [6, 3, 2, 4]])

    def test_embeddings_and_variable_lengths(self):
        for length in (1, 3, 6):
            ids = torch.zeros(2, length, dtype=torch.long)
            observed = []
            handle = self.model.blocks[0].register_forward_pre_hook(
                lambda module, inputs: observed.append(inputs[0])
            )
            try:
                output = self.model(ids)
            finally:
                handle.remove()
            self.assertEqual(output.logits.shape, (2, length, 7))
            self.assertIsNone(output.loss)
            self.assertIsNone(output.attentions)
            tokens = self.model.token_embedding.weight[0]
            positions = self.model.position_embedding.weight[:length]
            self.assertEqual(positions.shape, (length, 8))
            expected = (tokens + positions).expand(2, length, 8)
            torch.testing.assert_close(observed[0], expected)

    def test_pre_norm_residual_order(self):
        block = self.model.blocks[0]
        x = torch.randn(2, 4, 8) * 5 + 3
        update, _ = block.attention(block.attention_norm(x))
        residual = x + update
        expected = residual + block.mlp(block.mlp_norm(residual))
        actual, _ = block(x)
        torch.testing.assert_close(actual, expected)
        # Zero updates must leave even an unnormalized input unchanged.
        with torch.no_grad():
            block.attention.out_proj.weight.zero_()
            block.mlp.out_proj.weight.zero_()
        self.assertTrue(torch.equal(block(x)[0], x))

    def test_position_wise_gelu(self):
        mlp = FeedForward(replace(self.config, d_model=2, ffn_hidden_dim=2, bias=False))
        with torch.no_grad():
            mlp.in_proj.weight.copy_(torch.eye(2))
            mlp.out_proj.weight.copy_(torch.eye(2))
        x = torch.tensor([[[1., -1.], [3., 0.]]])
        expected = [v * (1 + math.erf(v / math.sqrt(2))) / 2 for v in (1, -1, 3, 0)]
        torch.testing.assert_close(mlp(x), torch.tensor(expected).view(1, 2, 2))
        torch.testing.assert_close(mlp(x[:, :1]), mlp(x)[:, :1])

    def test_loss_matches_manual_next_token_average(self):
        x, y = batch(torch.tensor([6, 1, 3, 4, 2]), 1, 4, generator=torch.Generator())
        self.assertEqual(y.tolist(), [[1, 3, 4, 2]])
        # Two different rows, including the final label of each window.
        x = torch.cat((x, torch.tensor([[2, 0, 4, 6]])))
        y = torch.cat((y, torch.tensor([[0, 4, 6, 5]])))
        result = self.model(x, y)
        self.assertEqual(result.loss.shape, ())
        self.assertTrue(torch.isfinite(result.loss))
        losses = []
        rows = result.logits.detach().reshape(-1, 7).tolist()
        for row, label in zip(rows, [1, 3, 4, 2, 0, 4, 6, 5], strict=True):
            losses.append(math.log(sum(math.exp(z) for z in row)) - row[label])
        self.assertAlmostEqual(result.loss.item(), sum(losses) / 8, places=6)

    def test_all_parameters_receive_finite_gradients(self):
        result = self.model(self.ids, (self.ids + 1) % 7)
        result.loss.backward()
        for name, parameter in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_weight_sharing_bias_and_exact_counts(self):
        # 56 token + 48 position + 2 * 532 block + 16 final LayerNorm.
        self.assertIs(self.model.lm_head.weight, self.model.token_embedding.weight)
        self.assertEqual(self.model.num_parameters(), 1184)
        untied = Transformer(replace(self.config, tie_weights=False))
        self.assertIsNot(untied.lm_head.weight, untied.token_embedding.weight)
        self.assertEqual(untied.num_parameters(), 1184 + 56)
        bias_free = Transformer(replace(self.config, bias=False))
        self.assertFalse(any(name.endswith(".bias") for name, _ in bias_free.named_parameters()))
        self.assertEqual(bias_free.num_parameters(), 1040)

    def test_seed_and_initialization(self):
        torch.manual_seed(17)
        replica = Transformer(self.config)
        for name, p in self.model.named_parameters():
            self.assertTrue(torch.equal(p, replica.get_parameter(name)))
            if name.endswith(".bias"):
                self.assertEqual(p.count_nonzero().item(), 0)
            elif "norm.weight" in name:
                self.assertTrue((p == 1).all())

    def test_invalid_inputs_and_targets(self):
        for invalid in (self.ids.float(), self.ids.int(), [1, 2]):
            with self.assertRaises(TypeError):
                self.model(invalid)
            with self.assertRaises(TypeError):
                self.model(self.ids, invalid)
        for invalid in (self.ids[0], self.ids.unsqueeze(-1), self.ids[:0],
                        self.ids[:, :0], torch.zeros(2, 7, dtype=torch.long),
                        self.ids - 1, self.ids + 1):
            with self.assertRaises(ValueError):
                self.model(invalid)
            with self.assertRaises(ValueError):
                self.model(self.ids, invalid)
        with self.assertRaises(ValueError):
            self.model(self.ids, self.ids[:, :-1])

    def test_dropout_and_optional_snapshots(self):
        model = Transformer(replace(self.config, dropout=0.5))
        active = model(self.ids, return_attentions=True)
        self.assertEqual(len(active.attentions), 2)
        for weights in active.attentions:
            self.assertEqual(weights.shape, (2, 2, 4, 4))
            self.assertFalse(weights.requires_grad)
            torch.testing.assert_close(weights.sum(-1), torch.ones(2, 2, 4))
        self.assertFalse(torch.equal(active.logits, model(self.ids).logits))
        model.eval()
        first = model(self.ids)
        second = model(self.ids, return_attentions=True)
        self.assertTrue(torch.equal(first.logits, second.logits))
        self.assertIsNone(model(self.ids).attentions)

    def test_no_future_token_leakage_through_stack(self):
        self.model.eval()
        original = self.model(self.ids).logits
        for cut in (1, 2, 3):
            changed = self.ids.clone()
            changed[:, cut:] = (changed[:, cut:] + 1) % 7
            perturbed = self.model(changed).logits
            self.assertTrue(torch.equal(original[:, :cut], perturbed[:, :cut]))
            self.assertFalse(torch.equal(original[:, cut:], perturbed[:, cut:]))

    def test_state_dict_round_trip(self):
        self.model.eval()
        reference = self.model(self.ids).logits
        buffer = BytesIO()
        torch.save(self.model.state_dict(), buffer)
        buffer.seek(0)
        restored = Transformer(self.config).eval()
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        self.assertIs(restored.lm_head.weight, restored.token_embedding.weight)
        self.assertTrue(torch.equal(reference, restored(self.ids).logits))
