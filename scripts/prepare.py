"""Prepare or inspect Tiny Shakespeare and demonstrate next-token batches."""

import argparse
import json
from pathlib import Path
import tomllib

from nanollm.data.corpus import acquire

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "tinyshakespeare"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "prepare", "inspect", "demo"])
    parser.add_argument("kind", nargs="?", choices=["character", "bpe"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "data.toml")
    parser.add_argument("--refit", action="store_true", help="Rebuild prepared files and timings")
    args = parser.parse_args()
    if args.action == "download":
        acquire(DATA)
        print((DATA / "manifest.json").read_text(encoding="utf-8"))
        return
    if not args.kind:
        parser.error("Select character or bpe")
    import torch
    from nanollm.data.batches import batch
    from nanollm.data.prepared import load_prepared, prepare

    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    if args.action == "prepare":
        acquire(DATA)
        options = config["bpe"] if args.kind == "bpe" else {}
        stats = DATA / args.kind / "stats.json"
        if (args.refit or not stats.exists()
                or json.loads(stats.read_bytes())["options"] != options):
            prepare(DATA, args.kind, **options)
    tokenizer, splits, report = load_prepared(DATA, args.kind)
    if args.action != "demo":
        print(json.dumps(report, indent=2))
        if args.kind == "bpe":
            print("Fitting bytes", tokenizer.fit_bytes)
            for i, pair in enumerate(tokenizer.merges[:5], 256):
                print(pair, "->", i, tokenizer.vocab[i])
        else:
            print(ascii(tokenizer.characters))
        return
    params = config["batch"]
    for offset, (name, tokens) in enumerate(splits.items()):
        seed = params["seed"] + offset
        generator = torch.Generator().manual_seed(seed)
        x, y = batch(tokens, params["batch_size"], params["context_length"],
                     generator=generator)
        print(name, "seed", seed, "X", x.shape, x.dtype, "Y", y.shape, y.dtype)
        if name == "train":
            for label, row in (("X", x[0]), ("Y", y[0])):
                ids = row.tolist()
                print(label, ids)
                print(ascii(tokenizer.decode(ids)))


if __name__ == "__main__":
    main()
