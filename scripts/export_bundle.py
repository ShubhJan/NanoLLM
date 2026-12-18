"""Export inference-only files from a trusted local NanoLLM checkpoint."""

import argparse
from pathlib import Path

import torch

from nanollm.inference.bundle import export_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="Specify the matching JSON if relocated")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        torch.set_num_threads(1)
        checksum = export_bundle(args.checkpoint, args.output, args.tokenizer)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(args.output, "manifest SHA-256", checksum)


if __name__ == "__main__":
    main()
