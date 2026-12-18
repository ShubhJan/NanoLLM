"""Small, offline literary sources and one-update CPU checkpoints."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from nanollm.data import documents as docs
from nanollm.data import sources
from nanollm.data.corpus import digest, write_json
from nanollm.data.prepared import corpus_parts, load_prepared, prepare
from nanollm.inference.loader import load_inference
from nanollm.training.checkpoint import load_checkpoint, save_checkpoint
from nanollm.training.config import TrainingConfig
from nanollm.training.loop import train
from playground import lab, reports


def book(text):
    return ("preface\r\n*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\r\n"
            f"byline\r\n{text}\r\n*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\r\n"
            "postscript").encode()


def prefix(*stories):
    return docs.MARKER.join([b"cut"] + [s.encode() for s in stories] + [b"\xf0"])


class BoundaryTests(unittest.TestCase):
    def test_reviewed_lines_keep_words_and_indentation(self):
        self.assertEqual(docs.clean_edition(book("  Project Gutenberg appeared.\r\n  END"), 3, 5),
                         "  Project Gutenberg appeared.\n  END")

    def test_envelope_and_bounds_required(self):
        for raw, start, end in [(book("x") * 2, 3, 4), (b"no markers", 1, 2),
                                (book("x"), 0, 4), (book("x"), 3, 5)]:
            with self.assertRaises(ValueError):
                docs.clean_edition(raw, start, end)

    def test_duplicate_editions(self):
        seen = set()
        docs.unique_work("Story A", "Text with a break", seen)
        for title, body in [("story a!", "slightly changed"), ("Other", "Text with\na break")]:
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                docs.unique_work(title, body, seen)

    def test_edge_fragments_excluded_and_whitespace_preserved(self):
        self.assertEqual(docs.stories(prefix("  A!\n", "🌻"), 2, set()),
                         ([(1, "  A!\n"), (2, "🌻")], []))
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            docs.stories(prefix("A"), 2, set())

    def test_validation_skips_train_duplicates(self):
        seen = set()
        self.assertEqual(docs.stories(prefix("cat", "cat", "dog"), 2, seen)[1], [2])
        self.assertEqual(docs.stories(prefix("dog", "fox"), 1, seen), ([(2, "fox")], [1]))

    def test_range_ignored_fails_before_read(self):
        with patch.object(sources, "urlopen") as request:
            response = request.return_value.__enter__.return_value
            response.status = 200
            with self.assertRaisesRegex(ValueError, "bounded"):
                sources.fetch("https://example.org/example", 100, prefix=True)
            response.read.assert_not_called()

    def test_bounded_read_and_wrong_offset(self):
        with patch.object(sources, "urlopen") as request:
            response = request.return_value.__enter__.return_value
            response.status = 206
            response.headers = {"Content-Range": "bytes 0-2/1000"}
            response.read.return_value = b"abc"
            self.assertEqual(sources.fetch("https://example.org/data", 3, prefix=True), b"abc")
            response.read.assert_called_once_with(3)
            self.assertEqual(request.call_args.args[0].get_header("Range"), "bytes=0-2")
            response.headers = {"Content-Range": "bytes 2-4/1000"}
            with self.assertRaises(ValueError):
                sources.fetch("https://example.org/data", 3, prefix=True)

    def test_presets_are_domain_specific(self):
        self.assertIn("ROMEO:", lab.presets("tinyshakespeare"))
        self.assertIn("Beyond the ancient walls", lab.presets("lovecraft"))
        self.assertIn("Sam found a mysterious box", lab.presets("tinystories"))


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.books = self.root / "data/lovecraft"
        self.stories = self.root / "data/tinystories"
        self.raw = {"1": book("ab" * 120), "2": book("yy" * 100), "3": book("pq" * 100),
                    "train": prefix("cd" * 130), "validation": prefix("zz" * 130)}
        for attr, mapping in [
                ("WORKS", {1: "A", 2: "B", 3: "C"}), ("LINES", {n: (3, 4) for n in (1, 2, 3)}),
                ("HELD_OUT", {2}), ("COUNTS", {"train": 1, "validation": 1}),
                ("PINS", {key: digest(value) for key, value in self.raw.items()})]:
            self.enterContext(patch.object(docs, attr, mapping))

        def response(url, *args, **kwargs):
            if "TinyStories" in url:
                return self.raw["train" if "-train.txt" in url else "validation"]
            return self.raw[url.split("/")[-2]]

        self.download = self.enterContext(patch.object(sources, "fetch", side_effect=response))
        self.enterContext(patch.object(sources, "urlopen", side_effect=AssertionError))
        self.enterContext(patch("nanollm.training.records.source_status", return_value={}))
        self.enterContext(redirect_stdout(StringIO()))
        for root in (self.books, self.stories):
            docs.acquire_dataset(root, root.name)
            prepare(root, "bpe", target_size=257, prefix_bytes=80)

    def test_whole_works_and_provenance(self):
        data, name, checksum = corpus_parts(self.books)
        self.assertEqual(name, "lovecraft")
        self.assertEqual(data, {"train": "ab"*120 + "\n\n\n" + "pq"*100, "validation": "yy"*100})
        manifest = json.loads((self.books / "manifest.json").read_bytes())
        self.assertEqual(manifest["splits"]["train"]["ids"], ["A", "C"])
        self.assertEqual(manifest["splits"]["validation"]["ids"], ["B"])
        self.assertEqual(manifest["sources"]["2"]["original"]["sha256"], digest(self.raw["2"]))
        self.assertEqual(manifest["sources"]["2"]["cleaned"]["sha256"], digest(b"yy"*100))
        self.assertEqual(checksum, manifest["sha256"])

    def test_cache_is_offline(self):
        self.download.reset_mock()
        docs.acquire_dataset(self.stories, "tinystories")
        load_prepared(self.books, "bpe")
        self.download.assert_not_called()

    def test_manifest_tamper_and_missing_source(self):
        path = self.books / "manifest.json"
        record = json.loads(path.read_bytes())
        record["sources"]["1"]["split"] = "validation"
        write_json(path, record)
        with self.assertRaisesRegex(ValueError, "manifest"):
            corpus_parts(self.books)
        (self.stories / "raw/train.json").unlink()
        self.download.reset_mock()
        with self.assertRaises(FileNotFoundError):
            load_prepared(self.stories, "bpe")
        self.download.assert_not_called()

    def test_independent_bpe_never_fits_validation(self):
        for root, first, other in ((self.books, b"ab", "yy"), (self.stories, b"cd", "zz")):
            tok, ids, report = load_prepared(root, "bpe")
            self.assertEqual(tok.merges, [tuple(first)])
            self.assertEqual(report["fitting"]["sha256"], digest(first*40))
            self.assertEqual(ids["validation"][0].item(), ord(other[0]))
            self.assertEqual(tok.decode(tok.encode("🪐 हिन्दी")), "🪐 हिन्दी")

    def test_mixed_artifacts_fail_even_with_equal_vocab_sizes(self):
        for filename in ("tokenizer.json", "validation.u16", "stats.json"):
            path = self.stories / "bpe" / filename
            original = path.read_bytes()
            path.write_bytes((self.books / "bpe" / filename).read_bytes())
            with self.assertRaises(ValueError):
                load_prepared(self.stories, "bpe")
            path.write_bytes(original)

    def test_fitting_provenance_rechecked(self):
        path = self.books / "bpe/stats.json"
        report = json.loads(path.read_bytes())
        report["fitting"]["split"] = "validation"
        write_json(path, report)
        with self.assertRaisesRegex(ValueError, "fitting"):
            load_prepared(self.books, "bpe")

    def test_named_datasets_use_independent_directories(self):
        for name in docs.DATASETS:
            cfg = TrainingConfig.from_preset("cloud_nano", dataset_dir=f"data/{name}")
            self.assertEqual(cfg.dataset_dir, f"data/{name}")
        with self.assertRaises(ValueError):
            docs.acquire_dataset(self.books, "tinystories")
        with self.assertRaises(ValueError):
            docs.build(self.root, "unknown")

    def snapshot(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        cfg = TrainingConfig.from_preset(dataset_dir="data/lovecraft", tokenizer="bpe",
            max_steps=1, warmup_steps=0, context_length=4, batch_size=2, eval_batches=1, cpu_threads=1)
        train(cfg, root=self.root, run_id="fixture")
        return self.root / "checkpoints/fixture/best.pt"

    def test_checkpoint_identity_and_wrong_tokenizer(self):
        path = self.snapshot()
        model = load_inference(path, dataset_dir=self.books)
        self.assertEqual(model.identity["dataset"], "lovecraft")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_inference(path, dataset_dir=self.stories)

    def test_legacy_identity_and_unrecognized_dataset(self):
        path = self.snapshot()
        state = load_checkpoint(path)
        del state["dataset"]
        state["training_config"]["dataset_dir"] = "data/tinyshakespeare"
        state["segments"][-1]["training_config"]["dataset_dir"] = "data/tinyshakespeare"
        save_checkpoint(path, state)
        self.assertEqual(load_inference(path, dataset_dir=self.books).identity["dataset"], "tinyshakespeare")
        state["dataset"] = "../unknown"
        save_checkpoint(path, state)
        with self.assertRaisesRegex(ValueError, "dataset"):
            load_checkpoint(path)

    def test_verified_domain_discovery_and_loading(self):
        path = self.snapshot()
        state = load_checkpoint(path)
        spec = lab.Model("Fixture", "bpe", digest(path.read_bytes()), "lovecraft")
        pair = state["dataset_sha256"], state["tokenizer_sha256"]
        with patch.dict(lab.MODELS, {"fixture": spec}, clear=True), \
                patch.dict(lab.DOMAIN_HASHES, lovecraft=pair):
            self.assertEqual(lab.discover(self.root), (["fixture"], {}))
            self.assertEqual(lab.load_model("fixture", self.root).identity["dataset"], "lovecraft")
            with patch.dict(lab.DOMAIN_HASHES, lovecraft=("wrong", pair[1])):
                with self.assertRaisesRegex(ValueError, "identity"):
                    lab.load_model("fixture", self.root)
            path.write_bytes(b"unknown")
            self.assertEqual(lab.discover(self.root)[0], [])

    def test_dashboard_uses_best_hash_even_for_budget_stop(self):
        spec = lab.Model("Fixture", "bpe", "best", "lovecraft")
        run = "phase8-fixture"
        write_json(self.root / "runs" / run / "summary.json", dict(
            run_id=run, status="budget", completed_steps=5, best_step=3,
            cumulative_training_tokens=40, training_tokens_per_second=10, validation_loss=2))
        records = [dict(model=dict(checkpoint_sha256=key), bits_per_byte=value)
                   for key, value in (("latest", 3.0), ("best", 2.5))]
        write_json(self.root / "phase8/lovecraft-validation.json", dict(split="validation", records=records))
        with patch.dict(lab.MODELS, {run: spec}):
            data = reports.domain_summary(run, self.root)
            self.assertEqual((data["bpb"], data["status"]), (2.5, "budget"))
