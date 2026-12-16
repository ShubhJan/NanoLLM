"""Repeat a fit in memory and compare every token to the saved split IDs."""

import argparse
import json
from pathlib import Path
import sys

from nanollm.data.corpus import load_corpus, split_text
from nanollm.data.prepared import TOKENIZERS, load_prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=TOKENIZERS)
    kind = parser.parse_args().kind
    root = Path(__file__).resolve().parents[1] / "data" / "tinyshakespeare"
    report = json.loads((root / kind / "stats.json").read_bytes())
    splits = split_text(load_corpus(root))
    fresh = TOKENIZERS[kind](**report["options"])
    fresh.train(splits["train"])
    expected = {name: fresh.encode(text) for name, text in splits.items()}
    saved, tensors, _ = load_prepared(root, kind)
    for name, ids in expected.items():
        if tensors[name].tolist() != ids or saved.decode(ids) != splits[name]:
            raise ValueError(f"{name} differs from the repeat fit")
    total = sum(map(len, expected.values()))
    size = sum(len(part.encode()) for part in splits.values())
    print(kind, "repeat fit matches both streams,", size / total, "bytes/token")
    if sys.platform == "win32":
        import ctypes as c

        # PROCESS_MEMORY_COUNTERS starts with two DWORDs followed by eight SIZE_Ts.
        class Counters(c.Structure):
            _fields_ = [("size", c.c_uint32), ("faults", c.c_uint32),
                        ("peak", c.c_size_t), ("remaining", c.c_size_t * 7)]

        info = Counters()
        if c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1), c.byref(info), c.sizeof(info)):
            print("Process peak working set (MiB)", info.peak / 2**20)


if __name__ == "__main__":
    main()
