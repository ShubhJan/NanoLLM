import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from nanollm.tokenization import ByteBPE, CharacterTokenizer
from nanollm.tokenization.bpe import pair_counts


class CharacterTests(unittest.TestCase):
    def test_expected_vocabulary_and_order(self):
        for text in ("cab a\n", " aa\nbc"):
            tok = CharacterTokenizer()
            tok.train(text)
            self.assertEqual(tok.ids, {"\n": 0, " ": 1, "a": 2, "b": 3, "c": 4})
            self.assertEqual(tok.encode("cab a\n"), [4, 2, 3, 1, 2, 0])
            self.assertEqual(tok.decode([2, 0, 1]), "a\n ")

    def test_round_trip_and_unknown(self):
        tok = CharacterTokenizer()
        text = "Hey!\r\n नमस्ते 😀\t"
        tok.train(text)
        self.assertEqual(tok.decode(tok.encode(text)), text)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            tok.encode("Hey?")
        self.assertNotIn("?", tok.ids)


class BPETests(unittest.TestCase):
    def test_overlapping_counts(self):
        self.assertEqual(pair_counts([1, 1, 1, 2]), {(1, 1): 2, (1, 2): 1})

    def test_ties_merges_and_priority(self):
        tok = ByteBPE(258)
        tok.train("ababa")
        # ab and ba tie. ab wins, then there are no repeated pairs.
        self.assertEqual(tok.merges, [(97, 98)])
        tok.train("abababab")
        self.assertEqual(tok.merges, [(97, 98), (256, 256)])
        self.assertEqual(tok.encode("ababab"), [257, 256])

    def test_conflicting_rules(self):
        tok = ByteBPE(258)
        tok.train("bcbcbcabxab")
        self.assertEqual(tok.merges, [(98, 99), (97, 98)])
        self.assertEqual(tok.encode("abc"), [97, 256])

    def test_non_overlapping(self):
        tok = ByteBPE(257)
        tok.train("aaaaa")
        self.assertEqual(tok.encode("aaaaa"), [256, 256, 97])

    def test_limits_and_exhaustion(self):
        for size in (255, 65537, True, 256.5):
            with self.assertRaises(ValueError):
                ByteBPE(size)
        tok = ByteBPE(256)
        tok.train("aaaaa")
        self.assertEqual(tok.vocab_size, 256)
        tok = ByteBPE()
        tok.train("unique")
        self.assertEqual(tok.vocab_size, 256)

    def test_byte_limit(self):
        tok = ByteBPE(prefix_bytes=4)
        tok.train("ééxxxxxxxxxx")
        self.assertEqual(tok.fit_bytes, 4)
        self.assertEqual(tok.merges, [(195, 169)])
        self.assertEqual(tok.encode("xx"), [120, 120])

    def test_unicode_round_trips(self):
        tok = ByteBPE()
        tok.train("hello नमस्ते 🎓" * 3)
        for text in ("Hello, world!", "नमस्ते भारत", "🎓👩‍💻", "\t  \n\r\n", "é e\u0301"):
            self.assertEqual(tok.decode(tok.encode(text), errors="strict"), text)

    def test_utf8_policy(self):
        tok = ByteBPE()
        self.assertEqual(tok.decode([195, 169]), "é")
        with self.assertRaises(UnicodeDecodeError):
            tok.decode([255])
        self.assertEqual(tok.decode([255], errors="replace"), "\ufffd")
        with self.assertRaises(ValueError):
            tok.decode([255], errors="ignore")


class InterfaceTests(unittest.TestCase):
    def test_empty(self):
        for tok in (CharacterTokenizer(), ByteBPE()):
            tok.train("")
            self.assertEqual(tok.encode(""), [])
            self.assertEqual(tok.decode([]), "")

    def test_invalid_inputs(self):
        for tok in (CharacterTokenizer(), ByteBPE()):
            tok.train("ab")
            for method in (tok.train, tok.encode, tok.decode):
                with self.assertRaises(TypeError):
                    method(None)
            for token in (-1, tok.vocab_size):
                with self.assertRaises(ValueError):
                    tok.decode([token])
            for token in (False, "0", 0.0):
                with self.assertRaises(TypeError):
                    tok.decode([token])

    def test_deterministic_json(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "tok.json"
            for tok in (CharacterTokenizer(), ByteBPE(258, 8)):
                tok.train("abababab")
                tok.save(path)
                original = path.read_bytes()
                restored = type(tok).load(path)
                self.assertEqual(restored.encode("abab"), tok.encode("abab"))
                self.assertEqual(restored.decode(tok.encode("abab")), "abab")
                restored.save(path)
                self.assertEqual(path.read_bytes(), original)
                for key, bad in (("version", 2), ("type", "other")):
                    record = json.loads(original)
                    record[key] = bad
                    path.write_text(json.dumps(record), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        type(tok).load(path)
