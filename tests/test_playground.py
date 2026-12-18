"""Small local fixtures. The core suite needs neither Streamlit nor trained models."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from nanollm.inference.loader import InferenceModel
from nanollm.tokenization import ByteBPE, CharacterTokenizer
from playground import lab, reports, views


class LocalFiles(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()

    def write(self, relative, content):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path


class RegistryTests(LocalFiles):
    def setUp(self):
        super().setUp()
        self.weights = self.write("checkpoints/first/best.pt", "trusted")
        self.token = self.write("data/tinyshakespeare/character/tokenizer.json", "saved")
        self.digest = sha256(self.weights.read_bytes()).hexdigest()
        spec = lab.Model("Fixture", "character", self.digest)
        self.enterContext(patch.dict(lab.MODELS, dict(first=spec, second=spec), clear=True))
        self.enterContext(patch.dict(lab.TOKEN_HASHES, character=sha256(b"saved").hexdigest()))

    def test_discover_known_snapshots_only(self):
        self.write("checkpoints/other/best.pt", "trusted")
        available, issues = lab.discover(self.root)
        self.assertEqual(available, ["first"])
        self.assertIn("second", issues)

    def test_selection_order_and_fallback(self):
        self.write("checkpoints/second/best.pt", "trusted")
        self.assertEqual(lab.discover(self.root)[0], ["first", "second"])
        self.weights.write_bytes(b"changed")
        self.assertEqual(lab.discover(self.root)[0], ["second"])

    def test_tokenizer_checksum_before_load(self):
        self.token.write_bytes(b"changed")
        with patch.object(lab, "load_inference") as loader, self.assertRaisesRegex(ValueError, "SHA-256"):
            lab.load_model("first", self.root)
        loader.assert_not_called()

    def test_reject_mismatched_loader_identity(self):
        identity = dict(run_id="second", tokenizer="character", checkpoint_sha256=self.digest)
        with patch.object(lab, "load_inference", return_value=SimpleNamespace(identity=identity)) as load:
            with self.assertRaisesRegex(ValueError, "identity"):
                lab.load_model("first", self.root)
            load.assert_called_once_with(self.weights, self.token, device="cpu")

    def test_bad_tokenizer_structure(self):
        with self.assertRaises(ValueError):
            lab.load_tokenizer("character", self.root)


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        tok = CharacterTokenizer()
        tok.train("abc")
        config = SimpleNamespace(n_layers=2, n_heads=2, context_length=32, vocab_size=3)
        self.model = Mock(training=False, config=config)
        self.bundle = InferenceModel(self.model, tok, {})

    def test_attention_axes_and_selection(self):
        expected = torch.tensor([[1., 0.], [.25, .75]])

        def forward(ids, return_attentions):
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(ids.tolist(), [[1, 2]])
            self.assertTrue(return_attentions)
            layers = torch.zeros(2, 1, 2, 2, 2)
            layers[1, 0, 0] = expected
            return SimpleNamespace(attentions=layers)

        self.model.side_effect = forward
        ids, weights = lab.attention(self.bundle, "bc", 1, 0)
        self.assertEqual(ids, [1, 2])
        self.assertEqual(weights.shape, (2, 2))
        torch.testing.assert_close(weights, expected)
        html = views.heatmap(self.bundle.tokenizer, ids, weights)
        self.assertEqual(html.count('class="mask"'), 1)
        self.assertIn("0.250", html)

    def test_invalid_selections_never_run_model(self):
        for args in [("", 0, 0), ("a"*21, 0, 0), ("a", -1, 0), ("a", 0, 2), ("☀", 0, 0)]:
            with self.assertRaises(ValueError):
                lab.attention(self.bundle, *args)
        self.model.training = True
        with self.assertRaises(ValueError):
            lab.attention(self.bundle, "a", 0, 0)
        self.model.assert_not_called()

    def test_three_next_token_distributions_from_last_position(self):
        self.model.return_value.logits = torch.tensor([[[1., 1., 1.], [1., 4., 9.]]], dtype=torch.double).log()
        raw, adjusted, final = lab.distributions(self.bundle, "ab", lab.policy(2., 2, .59))
        for scores, ratios in zip((raw, adjusted, final), ([1, 4, 9], [1, 2, 3], [0, 0, 1])):
            torch.testing.assert_close(scores, torch.tensor(ratios, dtype=torch.double) / sum(ratios))
        self.model.assert_called_once()

    def test_settings_and_length_limits(self):
        self.assertIsNone(lab.policy(1., 0, 1.).top_k)
        for args in [(1, -1, 1), (1, True, 1), (1, 1, 0), (float("nan"), 2, .5)]:
            with self.assertRaises(ValueError):
                lab.policy(*args)
        for n in (False, 0, 257):
            with self.assertRaises(ValueError):
                lab.complete(self.bundle, "a", n, lab.Sampling(), 42, True)
        for prompt, seed in (("", 42), ("a", -1), ("Ω", 42)):
            with self.assertRaises(ValueError):
                lab.complete(self.bundle, prompt, 2, lab.Sampling(), seed, True)

    def test_fragment_labels_and_whitespace(self):
        tok = ByteBPE()
        self.assertEqual([lab.label(tok, i) for i in (240, 32, 10, 9)], [r"\xF0", "␣", "↵", "⇥"])
        self.assertEqual(tok.decode(tok.encode("नमस्ते 😃")), "नमस्ते 😃")

    def test_html_in_prompt_and_continuation_stays_text(self):
        result = SimpleNamespace(prompt="<img>&", continuation="  \n<script>alert(1)</script>")
        html = views.passage(result)
        self.assertIn("&lt;img&gt;&amp;", html)
        self.assertIn("  \n&lt;script&gt;", html)
        self.assertNotIn("<script>", html)
        self.assertEqual(result.continuation, "  \n<script>alert(1)</script>")


class ReportTests(LocalFiles):
    def test_sparse_curves_preserve_steps_and_real_zero(self):
        self.write("runs/x/metrics.csv", "completed_steps,training_loss,validation_loss\n0,,3\n20,0,2\n")
        self.assertEqual(reports.losses("x", self.root), [
            dict(Step=0, Split="Validation", Loss=3),
            dict(Step=20, Split="Training", Loss=0),
            dict(Step=20, Split="Validation", Loss=2)])

    def test_malformed_and_missing_measurements(self):
        with self.assertRaises(FileNotFoundError):
            reports.comparison(self.root)
        self.write("phase6/validation.json", "{")
        with self.assertRaises(ValueError):
            reports.comparison(self.root)
        self.write("runs/x/metrics.csv", "completed_steps,training_loss,validation_loss\n1,NaN,3")
        with self.assertRaises(ValueError):
            reports.losses("x", self.root)

    def test_checkpoint_must_match_summary(self):
        data = dict(run_id="x", best_step=9, status="completed", best_validation_loss=1.25, parameter_count=4)
        self.write("runs/x/summary.json", json.dumps(data))
        info = dict(run_id="x", completed_steps=9, parameters=4)
        self.assertEqual(reports.best_loss(info, self.root), 1.25)
        with self.assertRaises(ValueError):
            reports.best_loss(dict(info, completed_steps=10), self.root)

    def test_best_and_final_scores_cannot_be_swapped(self):
        model = dict(run_id="phase6-nano-bpe", checkpoint_sha256="best")
        data = dict(split="validation", aligned_bytes=True,
                    records=[dict(model=model, bits_per_byte=1.23)])
        self.write("phase6/validation-nano-best.json", json.dumps(data))
        self.assertEqual(reports.aligned_bpb(model, self.root), 1.23)
        with self.assertRaises(ValueError):
            reports.aligned_bpb(dict(model, checkpoint_sha256="final"), self.root)

    def test_test_provenance_required(self):
        self.write("phase7/tests.json", '{"passed":15,"recorded":""}')
        with self.assertRaises(ValueError):
            reports.test_status(self.root)
