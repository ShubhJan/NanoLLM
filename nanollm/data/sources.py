"""Bounded, cached downloads for reviewed literary editions and original TinyStories."""

from datetime import datetime, timezone
from http.client import HTTPException
import json
from time import sleep
from urllib.request import Request, urlopen

from .corpus import atomic_write, digest, write_json

AUTHOR = "H. P. Lovecraft"
# Each linked catalogue record credits Lovecraft and reports US public domain.
WORKS = {
    68283: "The Call of Cthulhu",
    70652: "At the Mountains of Madness",
    50133: "The Dunwich Horror",
    68236: "The Colour Out of Space",
    73181: "The Shadow over Innsmouth",
    31469: "The Shunned House",
    73547: "The Case of Charles Dexter Ward",
    68553: "The Festival",
    79842: "The Temple",
    79401: "Pickman's Model",
}
HELD_OUT = {68236, 79401}
MIRROR = "https://mirrors.xmission.com/gutenberg"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
STORIES = "https://huggingface.co/datasets/roneneldan/TinyStories"
COUNTS = {"train": 5000, "validation": 500}


def fetch(url, limit, *, prefix=False):
    """One bounded range per attempt. Never consume a full story archive."""
    headers = {"Range": f"bytes=0-{limit-1}"} if prefix else {}
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=60) as response:
                if prefix and (response.status != 206 or not response.headers.get(
                        "Content-Range", "").startswith(f"bytes 0-{limit-1}/")):
                    raise ValueError("Server did not honor the bounded prefix request")
                data = response.read(limit if prefix else limit + 1)
                if len(data) > limit or (prefix and len(data) != limit):
                    raise ValueError("Unexpected response size")
                return data
        except (OSError, HTTPException):
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def cached(path, url, limit, *, prefix=False, offline=False):
    receipt = path.with_suffix(".json")
    if offline or receipt.exists():
        meta = json.loads(receipt.read_bytes())
        data = path.read_bytes()
        if meta["url"] != url or digest(data) != meta["sha256"] or len(data) != meta["bytes"]:
            raise ValueError(f"Wrong source or corrupted cache at {path}")
    else:
        data = fetch(url, limit, prefix=prefix)
        if (b"<|endoftext|>" if prefix else b"PROJECT GUTENBERG") not in data:
            raise ValueError(f"Unexpected content from {url}")
        meta = dict(url=url, sha256=digest(data), bytes=len(data),
                    retrieved_utc=datetime.now(timezone.utc).isoformat())
        atomic_write(path, data)
        write_json(receipt, meta)
    return data, meta


def edition(root, number, *, offline=False):
    folder = "/".join(str(number)[:-1])
    url = f"{MIRROR}/{folder}/{number}/{number}-0.txt"
    return cached(root / "raw" / f"{number}.txt", url, 1_000_000, offline=offline)


def story_prefix(root, split, *, offline=False):
    name = "train" if split == "train" else "valid"
    url = f"{STORIES}/resolve/{REVISION}/TinyStories-{name}.txt"
    size = 6_000_000 if split == "train" else 900_000
    return cached(root / "raw" / f"{split}.prefix", url, size, prefix=True, offline=offline)
