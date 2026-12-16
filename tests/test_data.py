from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from nanollm.data import corpus
from nanollm.data.prepared import load_prepared, prepare
from nanollm.tokenization import ByteBPE, CharacterTokenizer


class DatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = b"abababababababababaa"
        self.network = self.enterContext(patch.object(corpus, "urlopen"))

    def cache(self, raw):
        self.enterContext(patch.object(corpus, "SHA256", sha256(raw).hexdigest()))
        self.network.return_value = BytesIO(raw)
        return corpus.acquire(self.root)

    def test_chronological_unicode_split(self):
        text = "é123456789A"
        expected = {"train": "é12345678", "validation": "9A"}
        self.assertEqual(corpus.split_text(text), expected)
        self.assertEqual(corpus.split_text(text), expected)
        info = corpus.dataset_manifest(text)
        self.assertEqual(info["train"]["end"], 9)
        self.assertEqual(info["validation"]["start"], 9)
        self.assertEqual(info["validation"]["end"], 11)
        self.assertEqual(info["train"]["bytes"], 10)
        self.assertEqual(info["validation"]["sha256"], sha256(b"9A").hexdigest())

    def test_cache_preserves_newlines(self):
        raw = "Hello!\r\né\n".encode()
        self.assertEqual(self.cache(raw), raw.decode())
        self.assertEqual(corpus.acquire(self.root), raw.decode())
        self.assertEqual((self.root / "input.txt").read_bytes(), raw)
        self.network.assert_called_once_with(corpus.SOURCE, timeout=20)

    @patch.object(corpus, "sleep")
    def test_bounded_retries_without_partial_file(self, sleep):
        self.network.side_effect = [TimeoutError(), BytesIO(b"error"), BytesIO(b"partial")]
        with self.assertRaisesRegex(ValueError, "checksum"):
            corpus.acquire(self.root)
        self.assertEqual(self.network.call_count, 3)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_damaged_manifest_and_raw(self):
        self.cache(self.raw)
        path = self.root / "manifest.json"
        info = json.loads(path.read_bytes())
        info["train"]["end"] = 19
        path.write_text(json.dumps(info), encoding="utf-8")
        with self.assertRaises(ValueError):
            corpus.load_corpus(self.root)
        (self.root / "input.txt").write_bytes(b"bad cache")
        with self.assertRaises(ValueError):
            corpus.download(self.root)

    def test_strict_unseen_and_no_bpe_leakage(self):
        text = self.cache(b"a" * 36 + b"zzzz")
        self.assertEqual(corpus.dataset_manifest(text)["unseen_validation_characters"], ["z"])
        with self.assertRaisesRegex(ValueError, "Unknown"):
            prepare(self.root, "character")
        prepare(self.root, "bpe")
        tok, tensors, _ = load_prepared(self.root, "bpe")
        self.assertEqual(tok.fit_bytes, 36)
        self.assertEqual(tensors["validation"].tolist(), [122] * 4)
        self.assertNotIn((122, 122), tok.merges)

    def test_prepared_round_trip_without_fitting(self):
        self.cache(self.raw)
        for kind, cls in (("character", CharacterTokenizer), ("bpe", ByteBPE)):
            prepare(self.root, kind)
            with patch.object(cls, "train", side_effect=AssertionError):
                tok, tensors, report = load_prepared(self.root, kind)
            self.assertEqual(report["dataset_sha256"], sha256(self.raw).hexdigest())
            self.assertEqual(tensors["train"].dtype, torch.long)
            self.assertEqual(tok.decode(tensors["train"].tolist()), "ab" * 9)
            self.assertEqual(tok.decode(tensors["validation"].tolist()), "aa")
        self.assertEqual((self.root / "character/train.u16").read_bytes(), b"\0\0\1\0" * 9)

    def test_artifact_checksums(self):
        self.cache(self.raw)
        for name in ("train.u16", "validation.u16", "tokenizer.json"):
            prepare(self.root, "character")
            path = self.root / "character" / name
            damaged = bytearray(path.read_bytes())
            damaged[0] ^= 1
            path.write_bytes(damaged)
            with self.assertRaises(ValueError):
                load_prepared(self.root, "character")
