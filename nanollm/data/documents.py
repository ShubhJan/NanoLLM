"""Whole-work and whole-story splits, with SHA-pinned original sources."""

import json
import re

from .corpus import acquire, atomic_write, describe, digest, write_json
from .sources import AUTHOR, COUNTS, HELD_OUT, REVISION, STORIES, WORKS, edition, story_prefix

DATASETS = ("tinyshakespeare", "lovecraft", "tinystories")
SEPARATOR = "\n\n\n"
MARKER = b"\n<|endoftext|>\n"
# Zero-based, half-open lines of the exact pinned editions. Keep epigraphs,
# internal notes, captions and chapter divisions. Drop external editorial matter.
LINES = {
    68283: (11, 1223), 70652: (39, 4668), 50133: (14, 1724), 68236: (21, 1136),
    73181: (24, 1729), 31469: (25, 1058), 73547: (39, 4445), 68553: (9, 354),
    79842: (15, 531), 79401: (14, 529),
}
PINS = {
    "31469": "7989402d9bf43059474dd73d0e3f8220c526cc2e84a281568873fe045567f75a",
    "50133": "b8fd8ad10813a633838f207e30cde8e41be6beddb3acbf3bccfed45b7b8d7093",
    "68236": "812526de74684dcf19f3697bc1905a749ced1d5888eadbd05f09996400f963d9",
    "68283": "f0a383a5bab34271e33033d449ec9d309ca748b7594b6eeea7e45338341d6fc6",
    "68553": "a88701b2be8b8afb1107dfcff8eb91d4a0a132fa109428c7f22ef8d1631b3531",
    "70652": "d2a109709c2306c03d829577c6b9c75c1e115e5d6e0428d52a2667ee006999c6",
    "73181": "40f9986b75c3c653d3e9ab8299d5b36b592b55532fee828a57e54a639f76c94a",
    "73547": "d9213bce05f0ae4c91e63e407c8663e6bcdd89ba96c5aa39f5153300824c9ffb",
    "79401": "93a0b61378aaa4a3a01fb111476b96abbf1d5122dc5f1ab9fc001cc06a8ddf38",
    "79842": "fbfe5c7a523bbf548d1d5f4c718654e7dbd941c3d8cacd5b5d39893b870bf791",
    "train": "f6bf332ce331dfb2eff1dc20bf6890b8c0546bcf0ce4c4438478227e0df12ad1",
    "validation": "c0a607f745fb1e76401ea17031eb3a0b7f2968c5b51c9a978748b72c0fc78940"
}


def clean_edition(raw, start, end):
    lines = raw.decode("utf-8-sig").replace("\r\n", "\n").split("\n")
    starts = [i for i, line in enumerate(lines) if line.startswith("*** START OF THE PROJECT GUTENBERG")]
    ends = [i for i, line in enumerate(lines) if line.startswith("*** END OF THE PROJECT GUTENBERG")]
    if len(starts) != 1 or len(ends) != 1 or not starts[0] < start < end <= ends[0]:
        raise ValueError("Unexpected Gutenberg envelope or edition boundary")
    body = "\n".join(lines[start:end]).strip("\n")
    if not body.strip():
        raise ValueError("Empty literary work")
    return body


def unique_work(title, body, seen):
    # Reject an alternate edition of a listed title or identical prose with new wrapping.
    keys = {("title", re.sub(r"\W+", "", title.casefold())),
            ("body", digest(" ".join(body.split()).encode()))}
    if seen.intersection(keys):
        raise ValueError(f"Duplicate literary work: {title}")
    seen.update(keys)


def stories(raw, count, seen):
    """Discard both edge fragments. Indices count markers before each complete record."""
    retained, skipped = [], []
    for index, item in enumerate(raw.split(MARKER)[1:-1], 1):
        sha = digest(item)
        if not item.strip() or sha in seen:
            skipped.append(index)
            continue
        retained.append((index, item.decode("utf-8")))
        seen.add(sha)
        if len(retained) == count:
            return retained, skipped
    raise ValueError("Insufficient complete unique stories in the bounded prefix")


def build(root, dataset, *, offline=False):
    parts = {"train": [], "validation": []}
    seen = set()
    sources = {}
    if dataset == "lovecraft":
        for n, title in WORKS.items():
            raw, receipt = edition(root, n, offline=offline)
            if digest(raw) != PINS[str(n)]:
                raise ValueError(f"Unreviewed Gutenberg edition {n}")
            body = clean_edition(raw, *LINES[n])
            unique_work(title, body, seen)
            split = "validation" if n in HELD_OUT else "train"
            parts[split].append((title, body))
            sources[str(n)] = dict(title=title, author=AUTHOR, gutenberg_id=n,
                catalogue=f"https://www.gutenberg.org/ebooks/{n}", split=split,
                rights="Project Gutenberg reports public domain in the USA",
                original=dict(receipt, characters=len(raw.decode("utf-8"))),
                lines=list(LINES[n]), cleaned=describe(body))
        policy = "Complete editions, pinned [start,end) lines, LF endings, trim outer LF"
    elif dataset == "tinystories":
        for split, count in COUNTS.items():
            raw, receipt = story_prefix(root, split, offline=offline)
            if digest(raw) != PINS[split]:
                raise ValueError(f"Unexpected TinyStories {split} prefix")
            parts[split], skipped = stories(raw, count, seen)
            sources[split] = dict(prefix=receipt, revision=REVISION, dataset=STORIES,
                license="CDLA-Sharing-1.0", skipped_indices=skipped,
                last_index=parts[split][-1][0], documents=count)
        policy = ("First unique nonempty records between LF <|endoftext|> LF markers "
                  "in original split order, train first. Drop both prefix edges. "
                  "1-based index counts preceding markers. Preserve interior bytes.")
    else:
        raise ValueError("Unknown document dataset")
    texts = {s: SEPARATOR.join(doc for _, doc in items) for s, items in parts.items()}
    splits = {s: dict(describe(texts[s]), documents=len(items),
                      ids=[i for i, _ in items]) for s, items in parts.items()}
    # Bind split identity, order and contents without creating an artificial cross-split pair.
    checksum = digest(bytes.fromhex(splits["train"]["sha256"]) +
                      bytes.fromhex(splits["validation"]["sha256"]))
    return texts, dict(dataset=dataset, sha256=checksum, sources=sources,
                       policy=policy, separator=SEPARATOR, splits=splits)


def load_documents(root, manifest):
    """Offline validation, including provenance, boundaries and the two saved texts."""
    dataset = manifest["dataset"]
    texts, expected = build(root, dataset, offline=True)
    if manifest != expected:
        raise ValueError("Document manifest mismatch")
    for split, text in texts.items():
        if (root / f"{split}.txt").read_bytes() != text.encode():
            raise ValueError(f"Damaged {split} text")
    return texts


def acquire_dataset(root, dataset):
    if dataset == "tinyshakespeare":
        acquire(root)
        return
    path = root / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_bytes())
        if manifest.get("dataset") != dataset:
            raise ValueError("Dataset name differs from manifest")
        load_documents(root, manifest)
        return
    texts, manifest = build(root, dataset)
    for split, text in texts.items():
        atomic_write(root / f"{split}.txt", text.encode())
    write_json(path, manifest)
