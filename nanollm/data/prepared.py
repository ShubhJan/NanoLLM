"""Fit on training text only and persist separate little-endian uint16 streams."""

from array import array
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

from nanollm.tokenization import ByteBPE, CharacterTokenizer
from .corpus import atomic_write, digest, load_corpus, split_text, write_json
from .documents import DATASETS, load_documents

TOKENIZERS = {"character": CharacterTokenizer, "bpe": ByteBPE}


def _little_endian(values):
    if sys.byteorder != "little":
        values.byteswap()
    return values


def corpus_parts(root):
    """Keep the legacy Shakespeare split and hash independent of directory names."""
    manifest = json.loads((root / "manifest.json").read_bytes())
    if root.name in DATASETS and root.name != manifest.get("dataset", "tinyshakespeare"):
        raise ValueError("Named dataset directory differs from manifest")
    if "dataset" in manifest:
        return load_documents(root, manifest), manifest["dataset"], manifest["sha256"]
    text = load_corpus(root)
    return split_text(text), "tinyshakespeare", digest(text.encode())


def prepare(root: Path, kind: str, **options) -> dict:
    splits, dataset, checksum = corpus_parts(root)
    directory = root / kind
    tokenizer = TOKENIZERS[kind](**options)
    start = perf_counter()
    tokenizer.train(splits["train"])
    fit_seconds = perf_counter() - start
    if tokenizer.vocab_size > 65536:
        raise ValueError("Vocabulary too large for uint16 storage")
    directory.mkdir(exist_ok=True)
    path = directory / "tokenizer.json"
    tokenizer.save(path)
    report = {
        "type": kind, "vocab_size": tokenizer.vocab_size,
        "dataset": dataset, "dataset_sha256": checksum, "tokenizer_sha256": digest(path.read_bytes()),
        "tokenizer_bytes": path.stat().st_size, "fit_seconds": fit_seconds,
        "options": options, "format": "uint16-le", "splits": {},
    }
    if kind == "bpe":
        prefix = splits["train"].encode()[:tokenizer.fit_bytes]
        report["fitting"] = {"split": "train", "start_byte": 0, "bytes": len(prefix),
                             "sha256": digest(prefix), "merges": len(tokenizer.merges)}
    for name, part in splits.items():
        start = perf_counter()
        ids = tokenizer.encode(part)
        seconds = perf_counter() - start
        raw = _little_endian(array("H", ids)).tobytes()
        atomic_write(directory / f"{name}.u16", raw)
        size = len(part.encode())
        report["splits"][name] = {
            "tokens": len(ids), "utf8_bytes": size, "bytes_per_token": size / len(ids),
            "encoded_bytes": len(raw), "sha256": digest(raw), "encode_seconds": seconds,
        }
    write_json(directory / "stats.json", report)
    return report


def load_prepared(root: Path, kind: str):
    """Verify cache against source and metadata. No fitting or encoding."""
    splits, dataset, checksum = corpus_parts(root)
    directory = root / kind
    report = json.loads((directory / "stats.json").read_bytes())
    path = directory / "tokenizer.json"
    if (report["type"] != kind or report["format"] != "uint16-le"
            or report.get("dataset", "tinyshakespeare") != dataset
            or report["dataset_sha256"] != checksum
            or report["tokenizer_sha256"] != digest(path.read_bytes())):
        raise ValueError("Wrong dataset, tokenizer or storage format")
    tokenizer = TOKENIZERS[kind].load(path)
    if tokenizer.vocab_size != report["vocab_size"]:
        raise ValueError("Vocabulary size mismatch")
    if kind == "bpe" and ("fitting" in report or dataset != "tinyshakespeare"):
        prefix = splits["train"].encode()[:tokenizer.fit_bytes]
        expected = {"split": "train", "start_byte": 0, "bytes": len(prefix),
                    "sha256": digest(prefix), "merges": len(tokenizer.merges)}
        if report.get("fitting") != expected:
            raise ValueError("Incorrect tokenizer fitting provenance")
    tensors = {}
    for name, part in splits.items():
        raw = (directory / f"{name}.u16").read_bytes()
        stats = report["splits"][name]
        if len(raw) != 2 * stats["tokens"] or digest(raw) != stats["sha256"]:
            raise ValueError(f"Damaged {name} token stream")
        values = _little_endian(array("H", raw))
        ids = values.tolist()
        if tokenizer.decode(ids) != part:
            raise ValueError(f"Failed {name} round trip")
        tensors[name] = torch.tensor(ids, dtype=torch.long)
    return tokenizer, tensors, report
