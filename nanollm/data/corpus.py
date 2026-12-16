"""Byte-preserving cache and chronological split for Tiny Shakespeare."""

import hashlib
from http.client import HTTPException
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.request import urlopen

SOURCE = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            temp.write(data)
        Path(temp.name).replace(path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def write_json(path: Path, record: dict) -> None:
    content = json.dumps(record, indent=2, sort_keys=True) + "\n"
    atomic_write(path, content.encode())


def download(root: Path) -> Path:
    """Trust only the measured snapshot, even on a cache hit."""
    path = root / "input.txt"
    if path.exists():
        if digest(path.read_bytes()) != SHA256:
            raise ValueError("Cached input checksum mismatch. Inspect and move it before retrying.")
        return path
    for attempt in range(3):
        try:
            with urlopen(SOURCE, timeout=20) as response:
                raw = response.read(2_000_000)
            if digest(raw) != SHA256:
                raise ValueError("Unexpected Tiny Shakespeare checksum")
            raw.decode("utf-8")
            break
        except (OSError, HTTPException, ValueError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)
    atomic_write(path, raw)
    return path


def split_text(text: str) -> dict[str, str]:
    if len(text) < 2:
        raise ValueError("Need at least two characters for separate splits")
    boundary = len(text) * 9 // 10
    return {"train": text[:boundary], "validation": text[boundary:]}


def describe(text: str) -> dict:
    raw = text.encode()
    return {"bytes": len(raw), "characters": len(text), "sha256": digest(raw)}


def dataset_manifest(text: str) -> dict:
    splits = split_text(text)
    boundary = len(splits["train"])
    return {
        **describe(text),
        "source": SOURCE,
        "provenance": "William Shakespeare excerpts distributed with Andrej Karpathy's char-rnn",
        "rights": "No dataset-specific copyright notice or license verified for this compilation.",
        "encoding": "UTF-8 without normalization",
        "policy": "Chronological [start, end) Unicode code points, train ends at floor(9*N/10)",
        "train": dict(describe(splits["train"]), start=0, end=boundary),
        "validation": dict(describe(splits["validation"]), start=boundary, end=len(text)),
        "unseen_validation_characters": sorted(set(splits["validation"]) - set(splits["train"])),
    }


def load_corpus(root: Path) -> str:
    text = (root / "input.txt").read_bytes().decode()
    manifest = json.loads((root / "manifest.json").read_bytes())
    if manifest != dataset_manifest(text) or manifest["sha256"] != SHA256:
        raise ValueError("Dataset manifest or checksum mismatch")
    return text


def acquire(root: Path) -> str:
    text = download(root).read_bytes().decode()
    path = root / "manifest.json"
    if not path.exists():
        write_json(path, dataset_manifest(text))
    return load_corpus(root)
