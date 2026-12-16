"""Global byte-stream BPE. Internal string symbols represent integer IDs."""

from collections import Counter
from itertools import pairwise

from .serialization import Artifact, check_ids, check_text


def pair_counts(ids):
    """Count adjacent pairs including overlapping instances."""
    return Counter(pairwise(ids))


def merge(stream: str, pair: tuple[int, int], new_id: int) -> str:
    # One internal code point per token, unrelated to the input's Unicode.
    # replace scans left to right and consumes both symbols on a match.
    left, right = pair
    return stream.replace(chr(left) + chr(right), chr(new_id))


class ByteBPE(Artifact):
    kind = "bpe"

    def __init__(self, target_size=512, prefix_bytes=None):
        if type(target_size) is not int or not 256 <= target_size <= 65536:
            raise ValueError("Target size must be an integer from 256 to 65536")
        if prefix_bytes is not None and (type(prefix_bytes) is not int or prefix_bytes < 1):
            raise ValueError("Expected a positive byte limit or None")
        self.target_size = target_size
        self.prefix_bytes = prefix_bytes
        self._reset()

    def _reset(self):
        self.fit_bytes = 0
        self.merges = []
        self.vocab = [bytes([i]) for i in range(256)]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _add(self, pair):
        left, right = pair
        self.merges.append(pair)
        self.vocab.append(self.vocab[left] + self.vocab[right])

    def train(self, text: str) -> None:
        check_text(text)
        raw = text.encode("utf-8")[:self.prefix_bytes]
        self._reset()
        self.fit_bytes = len(raw)
        # Latin-1 maps each byte directly to the same numeric symbol.
        stream = raw.decode("latin-1")
        while self.vocab_size < self.target_size:
            counts = pair_counts(map(ord, stream))
            frequency = max(counts.values(), default=0)
            if frequency < 2:
                break
            pair = min(p for p, count in counts.items() if count == frequency)
            stream = merge(stream, pair, self.vocab_size)
            self._add(pair)

    def encode(self, text: str) -> list[int]:
        check_text(text)
        stream = text.encode("utf-8").decode("latin-1")
        for token, pair in enumerate(self.merges, 256):
            stream = merge(stream, pair, token)
        return list(map(ord, stream))

    def decode(self, token_ids: list[int], *, errors="strict") -> str:
        check_ids(token_ids, self.vocab_size)
        if errors not in ("strict", "replace"):
            raise ValueError("Expected strict or replace")
        raw = b"".join(self.vocab[i] for i in token_ids)
        return raw.decode("utf-8", errors=errors)

    def _state(self):
        return {"target_size": self.target_size, "prefix_bytes": self.prefix_bytes,
                "fit_bytes": self.fit_bytes, "merges": self.merges}

    @classmethod
    def _restore(cls, state):
        tokenizer = cls(state["target_size"], state["prefix_bytes"])
        rules = state["merges"]
        size = state["fit_bytes"]
        if type(size) is not int or size < 0 or (
            tokenizer.prefix_bytes is not None and size > tokenizer.prefix_bytes
        ):
            raise ValueError("Invalid fit size")
        if not isinstance(rules, list) or len(rules) > tokenizer.target_size - 256:
            raise ValueError("Invalid merge table")
        tokenizer.fit_bytes = size
        # Every learned symbol occurs in the fitting stream. Bound expansion
        # before concatenating bytes from an inconsistent merge table.
        for rule in rules:
            check_ids(rule, tokenizer.vocab_size)
            if len(rule) != 2 or sum(len(tokenizer.vocab[i]) for i in rule) > size:
                raise ValueError("Invalid merge")
            tokenizer._add(tuple(rule))
        return tokenizer
