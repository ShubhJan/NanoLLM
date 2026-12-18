"""Independent checks of the offset mask and layer state, including chunked decoding."""

from dataclasses import replace
import math
import unittest

import torch

from nanollm.inference.cache import KVCache, LayerCache
from nanollm.model import ModelConfig, Transformer
from nanollm.model.attention import CausalSelfAttention


class CacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(43)
        self.base = ModelConfig(11, 12, 2, 3, 7, 20)
        self.modern = replace(self.base, position_encoding="rope", normalization="rmsnorm",
                              feedforward="swiglu")
        self.ids = torch.tensor([[2, 1, 7, 3, 9, 8, 1], [4, 2, 3, 5, 6, 2, 2]])

    def test_rectangular_mask_by_hand(self):
        # Zero Q and K give uniform weights over visible values. With two old
        # tokens and two new ones the allowed rows must be 1110 and 1111.
        cfg = ModelConfig(4, 2, 1, 1, 4, 4, bias=False)
        layer = CausalSelfAttention(cfg).eval()
        cache = LayerCache()
        with torch.no_grad():
            layer.qkv.weight.zero_()
            layer.qkv.weight[4:].copy_(torch.eye(2))
            layer.out_proj.weight.copy_(torch.eye(2))
            layer(torch.tensor([[[3., 0.], [0., 6.]]]), cache=cache)
            out, weights = layer(torch.tensor([[[6., 3.], [7., 11.]]]), position_offset=2,
                                 return_weights=True, cache=cache)
        expected = torch.tensor([[[[1/3, 1/3, 1/3, 0.], [0.25, 0.25, 0.25, 0.25]]]])
        torch.testing.assert_close(weights, expected)
        torch.testing.assert_close(out, torch.tensor([[[3., 3.], [4., 5.]]]))

    def test_prefill_shapes_storage_and_detachment(self):
        for cfg in (self.base, self.modern):
            model = Transformer(cfg).double().eval()
            cache = KVCache(2)
            keys = set(model.state_dict())
            result = model.forward_cached(self.ids[:, :3], cache)
            self.assertEqual(cache.length, 3)
            self.assertEqual(cache.nbytes, 2 * 2 * 2 * 3 * 3 * 4 * 8)
            self.assertFalse(result.logits.requires_grad)
            self.assertIsNone(result.loss)
            for layer in cache.layers:
                for tensor in (layer.key, layer.value):
                    self.assertEqual(tensor.shape, (2, 3, 3, 4))
                    self.assertEqual(tensor.dtype, torch.float64)
                    self.assertEqual(tensor.device.type, "cpu")
                    self.assertIsNone(tensor.grad_fn)
                    self.assertFalse(tensor.requires_grad)
                    self.assertEqual(tensor.untyped_storage().nbytes(), tensor.numel() * 8)
            self.assertEqual(keys, set(model.state_dict()))

    def test_incremental_logits_and_lengths(self):
        for cfg in (self.base, self.modern):
            model = Transformer(cfg).eval()
            reference = model(self.ids).logits
            for chunks in ((3, 1, 1, 1, 1), (2, 3, 2), (7,)):
                with self.subTest(positions=cfg.position_encoding, chunks=chunks):
                    cache = KVCache(cfg.n_layers)
                    start = 0
                    for count in chunks:
                        end = start + count
                        out = model.forward_cached(self.ids[:, start:end], cache,
                                                   return_attentions=True)
                        self.assertEqual(cache.length, end)
                        self.assertEqual(out.attentions[0].shape, (2, 3, count, end))
                        torch.testing.assert_close(out.logits, reference[:, start:end],
                                                   atol=1e-6, rtol=1e-5)
                        start = end

    def test_rotated_keys_once_and_unrotated_values(self):
        layer = CausalSelfAttention(ModelConfig(4, 2, 1, 1, 5, 4, bias=False,
                                                position_encoding="rope")).double().eval()
        cache = LayerCache()
        x = torch.tensor([[[1., 0.]]], dtype=torch.float64)
        with torch.no_grad():
            layer.qkv.weight.copy_(torch.eye(2).repeat(3, 1))
            layer(x.expand(1, 2, 2), cache=cache)
            old = cache.key.clone()
            layer(x, cache=cache, position_offset=2)
        self.assertTrue(torch.equal(old, cache.key[:, :, :2]))
        expected = x.new_tensor([[math.cos(i), math.sin(i)] for i in range(3)])
        torch.testing.assert_close(cache.key[0, 0], expected, atol=1e-12, rtol=0)
        torch.testing.assert_close(cache.value[0, 0], x[0].expand(3, 2))

    def test_learned_position_indices(self):
        model = Transformer(self.base).eval()
        cache = KVCache(2)
        positions = []
        hook = model.position_embedding.register_forward_pre_hook(
            lambda mod, args: positions.append(args[0].tolist()))
        self.addCleanup(hook.remove)
        model.forward_cached(self.ids[:, :3], cache)
        model.forward_cached(self.ids[:, 3:5], cache)
        self.assertEqual(positions, [[0, 1, 2], [3, 4]])

    def test_incompatible_cache_and_overflow(self):
        model = Transformer(self.modern).eval()
        cache = KVCache(2)
        with self.assertRaises(ValueError):
            model.forward_cached(self.ids, KVCache(1))
        model.forward_cached(self.ids[:, :5], cache)
        for bad in (self.ids[:, :3], self.ids[:1, :1]):
            with self.assertRaises(ValueError):
                model.forward_cached(bad, cache)
        with self.assertRaises(ValueError):
            model.double().forward_cached(self.ids[:, :1], cache)
        self.assertEqual(cache.length, 5)

    def test_training_forward_is_independent_of_cached_call(self):
        model = Transformer(self.modern)
        before = model(self.ids, self.ids).logits.detach()
        cache = KVCache(2)
        with self.assertRaises(ValueError):
            model.forward_cached(self.ids, cache)
        model.eval().forward_cached(self.ids[:, :2], cache)
        out = model.train()(self.ids, self.ids)
        self.assertTrue(torch.equal(before, out.logits))
        out.loss.backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        self.assertEqual(cache.length, 2)
